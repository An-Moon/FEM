"""Fine-tune InternVLChatModel on ms-swift style JSONL (messages+images) WITHOUT ms-swift.

Input JSONL: each line like:
  {"messages": [{"role": "user"|"assistant"|"system", "content": "..."}, ...],
   "images": ["/abs/or/rel/path.jpg", ...]}

This script:
- Reuses InternVL official preprocessing (internvl3_5_gpt_oss) and collator.
- Enables flash-attn for gpt_oss via InternVL's `replace_gpt_oss_with_flash_sink_attn`.
- Optionally loads frequency pretraining weights (from `pretrain.py` checkpoints) to initialize FEM/fusion params.

Example (LoRA, close to your ms-swift baseline):
python -m internvl.train.finetune_swift_jsonl_freq \
  --model_name_or_path /root/autodl-tmp/InternVL3_5-4B \
  --data_jsonl /root/autodl-tmp/swift/train-set/swift_format.jsonl \
  --output_dir /autodl-fs/data/output/internvl_sft_freq \
  --conv_style internvl3_5_gpt_oss \
  --use_custom_flash_attn False \
  --use_llm_lora 16 \
  --use_backbone_lora 0 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-5 \
  --num_train_epochs 1 \
  --bf16 True \
  --save_steps 20 --save_total_limit 1 \
  --logging_steps 5 \
  --report_to wandb \
  --run_name internvl_sft_freq \
  --freq_pretrain_ckpt /autodl-fs/data/output/freq_pretrain/ckpt_step28000.pt \
  --resume_from_checkpoint /autodl-fs/data/output/internvl_sft_freq/checkpoint-20
"""

from __future__ import annotations

import json
import logging
import os
import sys
import argparse
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from transformers import AutoTokenizer, HfArgumentParser, Trainer, TrainingArguments, set_seed

from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from internvl.patch import concat_pad_data_collator, replace_gpt_oss_with_flash_sink_attn
from internvl.train.constants import (
	BOX_END_TOKEN,
	BOX_START_TOKEN,
	IMG_CONTEXT_TOKEN,
	IMG_END_TOKEN,
	IMG_START_TOKEN,
	QUAD_END_TOKEN,
	QUAD_START_TOKEN,
	REF_END_TOKEN,
	REF_START_TOKEN,
)
from internvl.train.dataset import (
	build_transform,
	dynamic_preprocess,
	preprocess_internvl3_5_gpt_oss_with_think,
)


logger = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class ModelArguments:
	model_name_or_path: str = field(
		default="/root/autodl-tmp/InternVL3_5-4B",
		metadata={"help": "Path to pretrained InternVLChatModel."},
	)
	vision_select_layer: int = field(
		default=-1,
		metadata={"help": "Which ViT layer to use (default: -1 last)."},
	)
	drop_path_rate: float = field(default=0.0)
	use_custom_flash_attn: bool = field(
		default=True,
		metadata={"help": "Enable flash-attn replacement for gpt_oss LLM."},
	)

	# Freezing/LoRA options (InternVLChatModel built-in wrappers)
	freeze_llm: bool = field(default=False)
	freeze_backbone: bool = field(default=False)
	freeze_mlp: bool = field(default=False)
	unfreeze_lm_head: bool = field(default=False)
	unfreeze_vit_layers: int = field(default=0)
	use_backbone_lora: int = field(default=0, metadata={"help": "LoRA rank for ViT (0 disables)."})
	use_llm_lora: int = field(default=0, metadata={"help": "LoRA rank for LLM (0 disables)."})


@dataclass
class DataArguments:
	data_jsonl: str = field(
		default="/root/autodl-tmp/swift/train-set/swift_format.jsonl",
		metadata={"help": "Path to swift_format.jsonl"},
	)
	image_root: str = field(
		default="/",
		metadata={"help": "Root prefix for relative image paths. For absolute paths, '/' works."},
	)

	conv_style: Literal["internvl3_5_gpt_oss"] = field(
		default="internvl3_5_gpt_oss",
		metadata={"help": "Conversation template name."},
	)

	max_seq_length: int = field(default=8192)
	force_image_size: int = field(default=448)
	down_sample_ratio: float = field(default=0.5)
	pad2square: bool = field(default=False)
	dynamic_image_size: bool = field(default=False)
	use_thumbnail: bool = field(default=False)
	min_dynamic_patch: int = field(default=1)
	max_dynamic_patch: int = field(default=12)
	normalize_type: Literal["imagenet", "clip", "siglip"] = field(default="imagenet")

	# Frequency pretraining initialization
	freq_pretrain_ckpt: Optional[str] = field(
		default=None,
		metadata={"help": "Path to freq pretrain checkpoint (best.pt or ckpt_step*.pt) to load FEM/fusion params."},
	)


def _preparse_resume_from_checkpoint(argv: List[str]) -> tuple[Optional[str], List[str]]:
	"""Parse --resume_from_checkpoint (underscore or hyphen) without conflicting with TrainingArguments.

	Different transformers versions may or may not include this flag in TrainingArguments.
	We pre-parse it and remove from argv to keep this script compatible across versions.
	"""
	pre = argparse.ArgumentParser(add_help=False)
	pre.add_argument(
		"--resume_from_checkpoint",
		"--resume-from-checkpoint",
		dest="resume_from_checkpoint",
		default=None,
		type=str,
	)
	known, remaining = pre.parse_known_args(argv)
	return known.resume_from_checkpoint, remaining


@dataclass
class RunArguments:
	"""Arguments that are *not* part of transformers.TrainingArguments.

	HF's TrainingArguments does not define --resume_from_checkpoint, so if we want
	to support passing it on CLI we must parse it ourselves and forward it to
	Trainer.train(resume_from_checkpoint=...).
	"""

	resume_from_checkpoint: Optional[str] = field(
		default=None,
		metadata={
			"help": "Path to a HuggingFace Trainer checkpoint dir (e.g. output_dir/checkpoint-50) to resume training."
		},
	)


def _resolve_image_path(root: str, image_path: str) -> str:
	if image_path.startswith("s3://"):
		return root + image_path
	if os.path.isabs(image_path):
		return image_path
	return os.path.join(root, image_path)


def _swift_to_internvl_conversations(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
	conversations: List[Dict[str, str]] = []
	for msg in messages:
		role = msg.get("role")
		content = msg.get("content", "")
		if role == "system":
			conversations.append({"from": "system", "value": content})
		elif role == "user":
			conversations.append({"from": "human", "value": content})
		elif role == "assistant":
			conversations.append({"from": "gpt", "value": content})
		else:
			# Unknown role: ignore.
			continue
	return conversations


class SwiftJsonlSFTDataset(Dataset):
	def __init__(
		self,
		data_jsonl: str,
		tokenizer,
		template_name: str,
		image_root: str,
		image_size: int,
		is_train: bool,
		pad2square: bool,
		dynamic_image_size: bool,
		use_thumbnail: bool,
		min_dynamic_patch: int,
		max_dynamic_patch: int,
		normalize_type: str,
		num_image_token: int,
	) -> None:
		super().__init__()
		self.tokenizer = tokenizer
		self.template_name = template_name
		self.image_root = image_root
		self.image_size = image_size
		self.is_train = is_train
		self.pad2square = pad2square
		self.dynamic_image_size = dynamic_image_size
		self.use_thumbnail = use_thumbnail
		self.min_dynamic_patch = min_dynamic_patch
		self.max_dynamic_patch = max_dynamic_patch
		self.normalize_type = normalize_type
		self.num_image_token = num_image_token

		with open(data_jsonl, "r", encoding="utf-8") as f:
			self.raw_lines = [line for line in f if line.strip()]

	def __len__(self) -> int:
		return len(self.raw_lines)

	def load_image(self, image_path: str) -> Image.Image:
		return Image.open(image_path).convert("RGB")

	def get_transform(self):
		return build_transform(
			is_train=self.is_train,
			input_size=self.image_size,
			pad2square=self.pad2square,
			normalize_type=self.normalize_type,
		)

	def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
		obj = json.loads(self.raw_lines[idx])
		messages = obj.get("messages")
		images = obj.get("images")
		if not isinstance(messages, list) or not isinstance(images, list) or len(images) == 0:
			raise ValueError("Each jsonl line must contain 'messages' list and non-empty 'images' list")
		if len(images) != 1:
			raise ValueError("This script currently supports exactly 1 image per sample (images length must be 1)")

		conversations = _swift_to_internvl_conversations(messages)
		if not conversations:
			raise ValueError("Empty conversations after role mapping")

		# Ensure the first *human* turn has an <image> placeholder.
		first_turn_idx = 1 if conversations[0]["from"] == "system" else 0
		if conversations[first_turn_idx]["from"] != "human":
			raise ValueError("Expected first non-system message to be from user")
		if "<image>" not in conversations[first_turn_idx]["value"]:
			conversations[first_turn_idx]["value"] = "<image>\n" + conversations[first_turn_idx]["value"]

		image_path = _resolve_image_path(self.image_root, images[0])
		image = self.load_image(image_path)

		if self.dynamic_image_size:
			pil_images = dynamic_preprocess(
				image,
				min_num=self.min_dynamic_patch,
				max_num=self.max_dynamic_patch,
				image_size=self.image_size,
				use_thumbnail=self.use_thumbnail,
			)
		else:
			pil_images = [image]

		transform = self.get_transform()
		pixel_values = torch.stack([transform(im) for im in pil_images])
		num_patches = pixel_values.size(0)
		if not self.dynamic_image_size:
			assert num_patches == 1

		# Use the "with_think" variant to avoid an eos-selection bug in preprocess_internvl3_5_gpt_oss.
		ret = preprocess_internvl3_5_gpt_oss_with_think(
			self.template_name,
			[deepcopy(conversations)],
			self.tokenizer,
			[self.num_image_token * num_patches],
			group_by_length=False,
			use_packed_ds=False,
			ds_name="swift_jsonl",
			num_image=1,
		)

		input_ids = ret["input_ids"][0]
		labels = ret["labels"][0]
		attention_mask = ret["attention_mask"][0]

		position_ids = attention_mask.long().cumsum(-1) - 1
		position_ids.masked_fill_(attention_mask == 0, 1)

		image_end_token_id = self.tokenizer.convert_tokens_to_ids(IMG_END_TOKEN)
		assert (input_ids == image_end_token_id).sum() == 1, "image tokens are truncated"

		return {
			"input_ids": input_ids,
			"labels": labels,
			"attention_mask": attention_mask,
			"position_ids": position_ids,
			"pixel_values": pixel_values,
			"image_flags": torch.tensor([1] * num_patches, dtype=torch.long),
		}


def _load_freq_pretrain_weights(model: torch.nn.Module, ckpt_path: str) -> None:
	ckpt = torch.load(ckpt_path, map_location="cpu")
	state: Optional[Dict[str, torch.Tensor]] = None
	if isinstance(ckpt, dict):
		# Common patterns used by different training scripts.
		for key in ("model", "state_dict", "module", "model_state_dict"):
			maybe = ckpt.get(key)
			if isinstance(maybe, dict):
				state = maybe
				break
		# Some checkpoints store weights at top-level.
		if state is None and all(isinstance(k, str) for k in ckpt.keys()):
			# Heuristic: looks like a plain state_dict.
			state = ckpt  # type: ignore[assignment]
	if not isinstance(state, dict):
		raise ValueError(f"Unexpected checkpoint format at: {ckpt_path}")

	# Measure how many keys can be loaded to avoid silently doing nothing.
	model_keys = set(model.state_dict().keys())
	state_keys = set(state.keys())
	matched = len(model_keys & state_keys)
	logger.info(
		"[freq_pretrain] ckpt keys=%d, model keys=%d, matched keys=%d",
		len(state_keys),
		len(model_keys),
		matched,
	)

	missing, unexpected = model.load_state_dict(state, strict=False)
	if unexpected:
		logger.warning("[freq_pretrain] unexpected keys (head): %s", unexpected[:20])
	if missing:
		logger.info("[freq_pretrain] missing keys count: %d", len(missing))
	if matched == 0:
		logger.warning(
			"[freq_pretrain] No keys loaded from freq pretrain checkpoint! Please check the checkpoint format and key names."
		)


def _looks_like_hf_trainer_checkpoint(path: str) -> bool:
	"""Heuristic: is `path` a HF Trainer checkpoint directory (checkpoint-*/)?"""
	if not path or not os.path.isdir(path):
		return False
	# Common Trainer artifacts
	if os.path.exists(os.path.join(path, "trainer_state.json")):
		return True
	if os.path.exists(os.path.join(path, "optimizer.pt")) or os.path.exists(os.path.join(path, "scheduler.pt")):
		return True
	# Model shards (full weights) or adapter-only weights
	if os.path.exists(os.path.join(path, "model.safetensors")):
		return True
	if os.path.exists(os.path.join(path, "adapter_model.safetensors")):
		return True
	# Name convention
	if os.path.basename(os.path.normpath(path)).startswith("checkpoint-"):
		return True
	return False


def main() -> None:
	# resume_from_checkpoint is handled by TrainingArguments directly in modern transformers.
	# We rely on HfArgumentParser to parse it.

	parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
	if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
		# If we pass only one argument to the script and it's the path to a json file,
		# let's parse it to get our arguments.
		model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
	else:
		model_args, data_args, training_args = parser.parse_args_into_dataclasses()

	# Prefer TrainingArguments if it has resume_from_checkpoint; fall back to CLI pre-parse.
	resume_from_checkpoint = training_args.resume_from_checkpoint

	# Keep multimodal columns.
	training_args.remove_unused_columns = False

	logging.basicConfig(
		format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
		datefmt="%m/%d/%Y %H:%M:%S",
		handlers=[logging.StreamHandler(sys.stdout)],
		level=logging.INFO,
	)

	logger.info(
		"Run args: model_name_or_path=%s resume_from_checkpoint=%s freq_pretrain_ckpt=%s",
		model_args.model_name_or_path,
		resume_from_checkpoint,
		data_args.freq_pretrain_ckpt,
	)

	# Hard-validate resume path to avoid silently training from scratch.
	resume_path = resume_from_checkpoint
	if resume_path:
		if not os.path.isdir(resume_path):
			raise FileNotFoundError(
				f"resume_from_checkpoint does not exist or is not a directory: {resume_path}"
			)
		trainer_state_path = os.path.join(resume_path, "trainer_state.json")
		if os.path.exists(trainer_state_path):
			try:
				with open(trainer_state_path, "r", encoding="utf-8") as f:
					state = json.load(f)
				logger.info(
					"Resume checkpoint detected: %s (global_step=%s epoch=%s)",
					resume_path,
					state.get("global_step"),
					state.get("epoch"),
				)
			except Exception as e:
				logger.warning("Failed to read trainer_state.json at %s: %s", trainer_state_path, e)
		else:
			logger.warning(
				"resume_from_checkpoint=%s has no trainer_state.json; will still attempt to resume, "
				"but if this isn't a Trainer checkpoint you may effectively start from scratch.",
				resume_path,
			)

	set_seed(training_args.seed)

	tokenizer = AutoTokenizer.from_pretrained(
		model_args.model_name_or_path,
		add_eos_token=False,
		trust_remote_code=True,
		use_fast=False,
	)
	tokenizer.model_max_length = data_args.max_seq_length

	token_list = [
		IMG_START_TOKEN,
		IMG_END_TOKEN,
		IMG_CONTEXT_TOKEN,
		QUAD_START_TOKEN,
		QUAD_END_TOKEN,
		REF_START_TOKEN,
		REF_END_TOKEN,
		BOX_START_TOKEN,
		BOX_END_TOKEN,
	]
	num_new_tokens = tokenizer.add_tokens(token_list, special_tokens=True)
	img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

	logger.info("Loading InternVLChatModel from %s", model_args.model_name_or_path)
	config = InternVLChatConfig.from_pretrained(model_args.model_name_or_path)
	config.vision_config.drop_path_rate = model_args.drop_path_rate

	config.template = data_args.conv_style
	config.select_layer = model_args.vision_select_layer
	config.dynamic_image_size = data_args.dynamic_image_size
	config.use_thumbnail = data_args.use_thumbnail
	config.pad2square = data_args.pad2square
	config.force_image_size = data_args.force_image_size
	config.min_dynamic_patch = data_args.min_dynamic_patch
	config.max_dynamic_patch = data_args.max_dynamic_patch

	# For non-gpt_oss, prefer flash_attention_2.
	if getattr(config.llm_config, "model_type", None) != "gpt_oss":
		config.llm_config._attn_implementation = "flash_attention_2"

	model = InternVLChatModel.from_pretrained(
		model_args.model_name_or_path,
		torch_dtype=torch.bfloat16 if training_args.bf16 else None,
		config=config,
	)

	model.img_context_token_id = img_context_token_id
	model.tokenizer = tokenizer

	# Follow official finetune behavior: resize pos embeddings & compute num_image_token.
	patch_size = model.config.vision_config.patch_size
	if model.config.vision_config.image_size != data_args.force_image_size:
		logger.info(
			"Resizing position embedding from %s to %s",
			model.config.vision_config.image_size,
			data_args.force_image_size,
		)
		model.vision_model.resize_pos_embeddings(
			old_size=model.config.vision_config.image_size,
			new_size=data_args.force_image_size,
			patch_size=patch_size,
		)
		model.config.vision_config.image_size = data_args.force_image_size
	model.config.force_image_size = data_args.force_image_size
	model.num_image_token = int(
		(data_args.force_image_size // patch_size) ** 2 * (data_args.down_sample_ratio**2)
	)

	if num_new_tokens > 0:
		model.language_model.resize_token_embeddings(len(tokenizer))
		output_embeddings = model.language_model.get_output_embeddings().weight.data
		output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
		output_embeddings[-num_new_tokens:] = output_embeddings_avg
		model.config.llm_config.vocab_size = len(tokenizer)
		model.language_model.config.vocab_size = len(tokenizer)

	model.language_model.config.use_cache = False
	if getattr(training_args, "gradient_checkpointing", False):
		model.vision_model.gradient_checkpointing = True
		model.vision_model.encoder.gradient_checkpointing = True
		model.language_model._set_gradient_checkpointing()
		logger.info("gradient_checkpointing is enabled")

	if model_args.use_custom_flash_attn:
		llm_model_type = getattr(getattr(model, "config", None), "llm_config", None)
		llm_model_type = getattr(llm_model_type, "model_type", None)
		if llm_model_type == "gpt_oss":
			replace_gpt_oss_with_flash_sink_attn(model.language_model, use_varlen=False)
			logger.info("Enabled flash sink attention for gpt_oss")
		else:
			logger.warning(
				"use_custom_flash_attn=True is only supported for gpt_oss, but current llm_model_type=%s. "
				"Skip flash sink attn patch; will rely on transformers attention implementation.",
				llm_model_type,
			)

	if resume_from_checkpoint:
		logger.info("Resume mode: skip freq_pretrain loading.")
	elif _looks_like_hf_trainer_checkpoint(model_args.model_name_or_path):
		logger.info("Model path is a Trainer checkpoint: skip freq_pretrain.")
	elif data_args.freq_pretrain_ckpt:
		logger.info("Loading freq_pretrain_ckpt: %s", data_args.freq_pretrain_ckpt)
		_load_freq_pretrain_weights(model, data_args.freq_pretrain_ckpt)

	def _freeze_params(module: torch.nn.Module) -> None:
		for p in module.parameters():
			p.requires_grad = False

	if model_args.freeze_backbone and hasattr(model, "vision_model"):
		_freeze_params(model.vision_model)

	if model_args.freeze_llm and hasattr(model, "language_model"):
		model.language_model.eval()
		_freeze_params(model.language_model)

	if model_args.unfreeze_lm_head and hasattr(model, "language_model") and hasattr(model.language_model, "lm_head"):
		for p in model.language_model.lm_head.parameters():
			p.requires_grad = True

	if model_args.use_backbone_lora:
		model.wrap_backbone_lora(r=model_args.use_backbone_lora, lora_alpha=2 * model_args.use_backbone_lora)
		model.config.use_backbone_lora = model_args.use_backbone_lora

	if model_args.use_llm_lora:
		model.wrap_llm_lora(r=model_args.use_llm_lora, lora_alpha=2 * model_args.use_llm_lora)
		model.config.use_llm_lora = model_args.use_llm_lora

	# ---- FORCE device + dtype alignment ----
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)

	if training_args.bf16:
		model.to(torch.bfloat16)
	elif training_args.fp16:
		model.to(torch.float16)

	logger.info("Model moved to device %s with dtype %s",
				device,
				next(model.parameters()).dtype)

	if model_args.freeze_mlp and hasattr(model, "mlp1"):
		_freeze_params(model.mlp1)

	if model_args.unfreeze_vit_layers and hasattr(model, "vision_model"):
		layers = model.vision_model.encoder.layers[model_args.unfreeze_vit_layers :]
		for _, p in layers.named_parameters():
			p.requires_grad = True

	train_dataset = SwiftJsonlSFTDataset(
		data_jsonl=data_args.data_jsonl,
		tokenizer=tokenizer,
		template_name=data_args.conv_style,
		image_root=data_args.image_root,
		image_size=data_args.force_image_size,
		is_train=True,
		pad2square=data_args.pad2square,
		dynamic_image_size=data_args.dynamic_image_size,
		use_thumbnail=data_args.use_thumbnail,
		min_dynamic_patch=data_args.min_dynamic_patch,
		max_dynamic_patch=data_args.max_dynamic_patch,
		normalize_type=data_args.normalize_type,
		num_image_token=model.num_image_token,
	)

	trainer = Trainer(
		model=model,
		args=training_args,
		train_dataset=train_dataset,
		eval_dataset=None,
		tokenizer=tokenizer,
		data_collator=concat_pad_data_collator,
	)

	trainer.train(resume_from_checkpoint=resume_from_checkpoint)
	trainer.save_model(training_args.output_dir)

	# Force a full config.json (not a diff against default config) to keep the saved
	# checkpoint structurally complete and aligned with the original base directory.
	try:
		trainer.model.config.save_pretrained(training_args.output_dir, use_diff=False)
		logger.info("Saved full config.json (use_diff=False) to %s", training_args.output_dir)
	except TypeError:
		# Backward compatibility for older transformers versions.
		trainer.model.config.save_pretrained(training_args.output_dir)
		logger.info("Saved config.json to %s", training_args.output_dir)


if __name__ == "__main__":
	main()