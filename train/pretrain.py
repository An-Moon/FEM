"""Frequency-text alignment pretraining.

目标：只训练新增的频域模块/融合模块/多属性头，使图像频域特征与文本语义等级对齐。
数据：/root/autodl-tmp/swift/train-set/freq_metrics.json
其格式为 JSON list，每条包含：
- image_path: str
- sharpness/texture/brightness/contrast: float  四个属性的计算值，具体计算在/root/calculate_freq_metrics.py

我们将连续指标按分位数离散为 5 档(label 0~4)，并用更明确的语义 prompt 生成文本嵌入。
优化目标：L = L_sharpness + L_texture + L_brightness + L_contrast

python -m internvl.train.pretrain --output_dir /autodl-fs/data/output/freq_pretrain --max_steps 2000 --batch_size 1 --num_workers 0 --bf16 --pooling attn --freq_loss_weight 0.5 --log_every 100 --save_every 2000

先跑：--max_steps 1 --check_nan --check_grads 可加 --fp32_added_modules

python -m internvl.train.pretrain \
  --model_path /root/autodl-tmp/InternVL3_5-4B \
  --data_json /root/autodl-tmp/swift/train-set/freq_metrics.json \
  --output_dir /autodl-fs/data/output/freq_pretrain \
  --batch_size 8 --num_workers 4 --max_steps 28000 \
  --lr 5e-5 --weight_decay 0.01 --grad_clip 1.0 --fem_lr_mult 0.1 --fem_grad_clip 1 \
  --bf16 --pooling attn \
  --freq_loss_weight 1.5 --freq_loss_warmup_steps 200 \
  --train_freq_gate --train_logit_scale --train_freq_scale \
  --freq_gate_init 0.5 --freq_gate_min 0.1 --freq_gate_max 1.0 \
  --scalar_lr_mult 0.5 --gate_lr_mult 0.5 \
  --fuse_l2norm --fuse_rmsnorm --no-raise_on_nonfinite_vit \
  --val_ratio 0.1 --eval_every 2000 --best_metric val_acc \
  --log_every 200 --save_every 2000 --max_keep 2 \
  --wandb --wandb_project freq_pretrain --wandb_name fem_stage1_multi_attr

python train.py \
    --model_path /path/to/model \
    --data_json /path/to/data.json \
    --output_dir /path/to/output \
    
    # 基础配置
    --batch_size 16 \
    --lr 1e-4 \
    --max_steps 5000 \
    
    # FEM特殊配置
    --fem_lr_mult 0.1 \
    --fem_grad_clip 0.5 \
    --fp32_added_modules \
    
    # 损失配置
    --freq_loss_weight 0.5 \
    --freq_loss_warmup_steps 100 \
    
    # 优化配置
    --train_freq_gate \
    --train_logit_scale \
    --pooling attn \
    
    # 精度与加速
    --bf16 \
    --enable_flash_attn \
    
    # 调试
    --check_nan \
    --print_embed_shapes
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    # Running as package module: python -m internvl.train.pretrain
    from .dataset import build_transform
except Exception:
    # Running as standalone script: python pretrain.py
    _this_file = Path(__file__).resolve()
    _repo_root = _this_file.parents[2]  # .../internvl_chat_gpt_oss
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from internvl.train.dataset import build_transform
try:
    import wandb  # type: ignore
except Exception:
    wandb = None

ATTRIBUTES: Tuple[str, ...] = ("sharpness", "texture", "brightness", "contrast")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def quantile_bins(values: List[float], quantiles=(0.2, 0.4, 0.6, 0.8)) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.quantile(arr, quantiles).astype(np.float64)


def value_to_level(value: float, bins: np.ndarray) -> int:
    # bins: len=4, return 0~4
    return int(np.sum(value > bins))


@dataclass
class Sample:
    image_path: str
    labels: Dict[str, int]


class FreqMetricsDataset(Dataset):
    def __init__(
        self,
        json_path: str,
        image_size: int,
        is_train: bool,
        normalize_type: str = "imagenet",
        pad2square: bool = False,
        max_samples: int | None = None,
        data: Optional[List[Dict[str, Any]]] = None,
        bins: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__()

        if data is None:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            raise ValueError(f"Invalid dataset format: {json_path}")

        if max_samples is not None:
            data = data[: int(max_samples)]

        # Compute quantile bins for each attribute (or reuse provided bins)
        self._bins: Dict[str, np.ndarray] = {}
        if bins is None:
            for attr in ATTRIBUTES:
                values = [float(item[attr]) for item in data if attr in item]
                if len(values) == 0:
                    raise ValueError(f"Attribute '{attr}' not found in {json_path}")
                self._bins[attr] = quantile_bins(values)
        else:
            for attr in ATTRIBUTES:
                if attr not in bins:
                    raise ValueError(f"Provided bins missing attribute: {attr}")
                self._bins[attr] = np.asarray(bins[attr], dtype=np.float64)

        self.samples: List[Sample] = []
        for item in data:
            image_path = item.get("image_path")
            if not image_path:
                print(f"no image {image_path}")
                continue
            if not os.path.exists(image_path):
                print(f"no find {image_path}")
                continue
            labels: Dict[str, int] = {}
            ok = True
            for attr in ATTRIBUTES:
                if attr not in item:
                    ok = False
                    break
                labels[attr] = value_to_level(float(item[attr]), self._bins[attr])
            if not ok:
                continue
            self.samples.append(Sample(image_path=image_path, labels=labels))

        if len(self.samples) == 0:
            raise ValueError("No valid samples loaded.")

        self.transform = build_transform(
            is_train=is_train,
            input_size=image_size,
            pad2square=pad2square,
            normalize_type=normalize_type,
        )

    @property
    def bins(self) -> Dict[str, np.ndarray]:
        return self._bins

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        if not os.path.exists(sample.image_path):
            raise FileNotFoundError(sample.image_path)

        img = Image.open(sample.image_path).convert("RGB")
        pixel_values = self.transform(img)  # (3, H, W)

        out: Dict[str, Any] = {
            "pixel_values": pixel_values,
        }
        for attr in ATTRIBUTES:
            out[attr] = torch.tensor(sample.labels[attr], dtype=torch.long)
        return out


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    pixel_values = torch.stack([b["pixel_values"] for b in batch], dim=0)
    out: Dict[str, Any] = {"pixel_values": pixel_values}
    for attr in ATTRIBUTES:
        out[attr] = torch.stack([b[attr] for b in batch], dim=0)
    return out


def semantic_prompts() -> Dict[str, List[str]]:
    # 5-level, explicit semantic levels.
    levels = ["very low", "low", "medium", "high", "very high"]
    return {
        "sharpness": [
            f"A photo with {levels[0]} sharpness (very blurry).",
            f"A photo with {levels[1]} sharpness (blurry).",
            f"A photo with {levels[2]} sharpness (moderately sharp).",
            f"A photo with {levels[3]} sharpness (sharp).",
            f"A photo with {levels[4]} sharpness (extremely sharp).",
        ],
        "texture": [
            f"A photo with {levels[0]} texture (very smooth, lacking details).",
            f"A photo with {levels[1]} texture (smooth).",
            f"A photo with {levels[2]} texture (moderately detailed).",
            f"A photo with {levels[3]} texture (rich texture).",
            f"A photo with {levels[4]} texture (highly detailed, strong texture).",
        ],
        "brightness": [
            f"A photo with {levels[0]} brightness (very dark).",
            f"A photo with {levels[1]} brightness (dark).",
            f"A photo with {levels[2]} brightness (medium brightness).",
            f"A photo with {levels[3]} brightness (bright).",
            f"A photo with {levels[4]} brightness (very bright).",
        ],
        "contrast": [
            f"A photo with {levels[0]} contrast (very low contrast).",
            f"A photo with {levels[1]} contrast (low contrast).",
            f"A photo with {levels[2]} contrast (moderate contrast).",
            f"A photo with {levels[3]} contrast (high contrast).",
            f"A photo with {levels[4]} contrast (very high contrast).",
        ],
    }


@torch.no_grad()
def encode_prompts_with_causallm(
    lm: torch.nn.Module,
    tokenizer,
    prompts: List[str],
    device: torch.device,
) -> torch.Tensor:
    tokenizer.padding_side = "right"
    tokens = tokenizer(
        prompts,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    tokens = {k: v.to(device) for k, v in tokens.items()}
    outputs = lm(
        **tokens,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hidden = outputs.hidden_states[-1].to(dtype=torch.float32)  # (B, T, C)
    attn = tokens.get("attention_mask", None)
    if attn is None:
        pooled = hidden[:, -1, :]
    else:
        lengths = attn.sum(dim=1) - 1  # last non-pad index
        pooled = hidden[torch.arange(hidden.size(0), device=device), lengths]
    pooled = F.normalize(pooled, dim=-1)
    return pooled  # fp32


@torch.no_grad()
def build_text_embeddings(
    lm: torch.nn.Module,
    tokenizer,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    prompts_by_attr = semantic_prompts()
    text_embeds: Dict[str, torch.Tensor] = {}
    lm.eval()
    for attr in ATTRIBUTES:
        embeds = encode_prompts_with_causallm(
            lm=lm,
            tokenizer=tokenizer,
            prompts=prompts_by_attr[attr],
            device=device,
        )
        text_embeds[attr] = embeds  # (5, D)
    return text_embeds


def compute_multi_attribute_loss(
    attr_outputs: Dict[str, torch.Tensor],
    text_embeds_dict: Dict[str, torch.Tensor],
    labels_dict: Dict[str, torch.Tensor],
    logit_scale: torch.nn.Parameter,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    total_loss = torch.tensor(0.0, device=logit_scale.device)
    loss_dict: Dict[str, float] = {}

    if not torch.isfinite(logit_scale).all():
        raise RuntimeError(f"Non-finite logit_scale: {logit_scale}")
    # CLIP 通常会 clamp，避免 scale 过大造成不稳定
    logit_scale = logit_scale.clamp(min=-10.0, max=10.0)
    scale = logit_scale.exp()
    if not torch.isfinite(scale).all():
        raise RuntimeError(f"Non-finite scale: {scale}")
    for attr in ATTRIBUTES:
        img_feat = attr_outputs[attr].float()  # (B, D)
        text_feat = text_embeds_dict[attr].float()  # (5, D)
        labels = labels_dict[attr]  # (B,)

        if not torch.isfinite(img_feat).all():
            bad = (~torch.isfinite(img_feat)).sum().item()
            raise RuntimeError(
                f"Non-finite img_feat for {attr}: shape={tuple(img_feat.shape)}, bad={bad}, "
                f"min={float(torch.nan_to_num(img_feat).min())}, max={float(torch.nan_to_num(img_feat).max())}"
            )
        if not torch.isfinite(text_feat).all():
            bad = (~torch.isfinite(text_feat)).sum().item()
            raise RuntimeError(
                f"Non-finite text_feat for {attr}: shape={tuple(text_feat.shape)}, bad={bad}, "
                f"min={float(torch.nan_to_num(text_feat).min())}, max={float(torch.nan_to_num(text_feat).max())}"
            )

        logits = scale.float() * (img_feat @ text_feat.T)  # (B, 5)
        if not torch.isfinite(logits).all():
            bad = (~torch.isfinite(logits)).sum().item()
            scale_f = float(scale.detach().float().cpu())
            raise RuntimeError(
                f"Non-finite logits for {attr}: bad={bad}, scale={scale_f}, "
                f"logits_min={float(torch.nan_to_num(logits).min())}, logits_max={float(torch.nan_to_num(logits).max())}"
            )
        loss = F.cross_entropy(logits, labels)
        total_loss = total_loss + loss
        loss_dict[attr] = float(loss.detach().cpu())

    return total_loss, loss_dict


@torch.no_grad()
def compute_multi_attribute_metrics(
    attr_outputs: Dict[str, torch.Tensor],
    text_embeds_dict: Dict[str, torch.Tensor],
    labels_dict: Dict[str, torch.Tensor],
    logit_scale: torch.nn.Parameter,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute total loss + accuracy metrics for the multi-attribute CLIP-style objective.

    Metrics:
    - val/loss_total
    - val/loss_{attr}
    - val/acc_{attr}
    - val/acc_avg: mean of per-attr accuracies
    - val/acc_joint: all attributes correct for a sample
    """
    total_loss = torch.tensor(0.0, device=logit_scale.device)
    metrics: Dict[str, float] = {}

    if not torch.isfinite(logit_scale).all():
        raise RuntimeError(f"Non-finite logit_scale: {logit_scale}")
    logit_scale = logit_scale.clamp(min=-10.0, max=10.0)
    scale = logit_scale.exp()
    if not torch.isfinite(scale).all():
        raise RuntimeError(f"Non-finite scale: {scale}")

    # Joint accuracy: all four correct per sample
    joint_correct = None
    batch_size = None
    acc_list: List[float] = []

    for attr in ATTRIBUTES:
        img_feat = attr_outputs[attr].float()  # (B, D)
        text_feat = text_embeds_dict[attr].float()  # (5, D)
        labels = labels_dict[attr]  # (B,)
        if batch_size is None:
            batch_size = int(labels.shape[0])

        logits = scale.float() * (img_feat @ text_feat.T)  # (B, 5)
        loss = F.cross_entropy(logits, labels)
        total_loss = total_loss + loss

        preds = logits.argmax(dim=-1)
        correct = (preds == labels)
        acc = float(correct.float().mean().detach().cpu())
        metrics[f"loss_{attr}"] = float(loss.detach().cpu())
        metrics[f"acc_{attr}"] = acc
        acc_list.append(acc)

        if joint_correct is None:
            joint_correct = correct
        else:
            joint_correct = joint_correct & correct

    metrics["loss_total"] = float(total_loss.detach().cpu())
    metrics["acc_avg"] = float(sum(acc_list) / max(1, len(acc_list)))
    if joint_correct is not None:
        metrics["acc_joint"] = float(joint_correct.float().mean().detach().cpu())
    else:
        metrics["acc_joint"] = 0.0

    return total_loss, metrics


def freeze_module(module: torch.nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = False


def unfreeze_module(module: torch.nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad = True


def configure_trainable_params(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    # 先全冻结，再只打开新增部件
    for p in model.parameters():
        p.requires_grad = False

    # 不动视觉、不动语言
    if hasattr(model, "vision_model"):
        freeze_module(model.vision_model)
    if hasattr(model, "language_model"):
        freeze_module(model.language_model)

    # 仅训练新增模块（存在则打开）
    train_modules = [
        "fem_module",
        "fem_projector",
        "freq_fusion",
        "ln_q",
        "ln_kv",
        "ln_out",
        "multi_head",
        "freq_attr_head",
        "text_projector",
    ]
    for name in train_modules:
        if hasattr(model, name):
            unfreeze_module(getattr(model, name))

    # freq_gate / logit_scale 是否训练由主逻辑控制；这里不再强制冻结。

    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        raise RuntimeError("No trainable parameters found. Check module names.")
    return params


def cast_added_modules_to_fp32(model: torch.nn.Module) -> None:
    # 仅将新增可训练模块转为 fp32，避免 bf16 产生 NaN；冻结的大模型保持原 dtype 以节省显存。
    fp32_modules = [
        "fem_module",
        "fem_projector",
        "freq_fusion",
        "ln_q",
        "ln_kv",
        "ln_out",
        "multi_head",
        "freq_attr_head",
        "text_projector",
    ]
    for name in fp32_modules:
        if hasattr(model, name):
            getattr(model, name).to(dtype=torch.float32)

    if hasattr(model, "freq_gate") and isinstance(getattr(model, "freq_gate"), torch.nn.Parameter):
        model.freq_gate.data = model.freq_gate.data.float()

    if hasattr(model, "freq_scale") and isinstance(getattr(model, "freq_scale"), torch.nn.Parameter):
        model.freq_scale.data = model.freq_scale.data.float()


def init_added_modules(model: torch.nn.Module) -> None:
    """(Re)initialize newly-added modules to avoid uninitialized/garbage params.

    When loading via HF `from_pretrained` with meta/low-memory pathways, parameters
    that are missing from the checkpoint may not be reliably initialized.
    We explicitly reset new FEM/fusion/head modules here for numerical stability.
    """
    with torch.no_grad():
        if hasattr(model, "fem_module"):
            fem = model.fem_module
            if hasattr(fem, "reset_parameters"):
                fem.reset_parameters()
            # Always keep CLS token benign
            if hasattr(fem, "cls_token"):
                fem.cls_token.data = torch.nan_to_num(fem.cls_token.data, nan=0.0, posinf=0.0, neginf=0.0)
                fem.cls_token.data.zero_()

        if hasattr(model, "fem_projector") and hasattr(model.fem_projector, "reset_parameters"):
            model.fem_projector.reset_parameters()

        # nn.MultiheadAttention uses a private reset, but it's safe for fresh init
        if hasattr(model, "freq_fusion"):
            if hasattr(model.freq_fusion, "_reset_parameters"):
                model.freq_fusion._reset_parameters()
            elif hasattr(model.freq_fusion, "reset_parameters"):
                model.freq_fusion.reset_parameters()

        for ln_name in ("ln_q", "ln_kv", "ln_out"):
            if hasattr(model, ln_name) and hasattr(getattr(model, ln_name), "reset_parameters"):
                getattr(model, ln_name).reset_parameters()

        if hasattr(model, "multi_head"):
            model.multi_head.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)

        if hasattr(model, "freq_attr_head"):
            model.freq_attr_head.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)

        if hasattr(model, "text_projector") and hasattr(model.text_projector, "reset_parameters"):
            model.text_projector.reset_parameters()

def _cleanup_old_checkpoints(save_dir: str, max_keep: int) -> None:
    import glob
    import os
    import re

    paths = glob.glob(os.path.join(save_dir, "ckpt_step*.pt"))

    if len(paths) <= max_keep:
        return

    def step_of(p: str) -> int:
        m = re.search(r"ckpt_step(\d+)\.pt$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    # 按 step 排序
    paths.sort(key=step_of)

    # 删除最旧的
    to_delete = paths[:-max_keep]

    for p in to_delete:
        try:
            os.remove(p)
            print(f"[Checkpoint] Removed old checkpoint: {p}")
        except Exception as e:
            print(f"[Checkpoint] Failed to remove {p}: {e}")

def save_checkpoint(
    save_dir: str,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    use_legacy_serialization: bool = False,
    max_keep: int = 1,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"ckpt_step{step}.pt")
    tmp_path = ckpt_path + ".tmp"

    def _disk_status(path: str) -> str:
        try:
            usage = shutil.disk_usage(path)
            return f"disk free={usage.free/1024**3:.2f}GB, used={usage.used/1024**3:.2f}GB, total={usage.total/1024**3:.2f}GB"
        except Exception:
            return "disk status unavailable"

    # 只保存可训练参数，避免占用过大
    trainable_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if any(part in k for part in [
            "fem_module",
            "fem_projector",
            "freq_fusion",
            "ln_q",
            "ln_kv",
            "ln_out",
            "freq_gate",
            "freq_scale",
            "multi_head",
            "freq_attr_head",
            "text_projector",
        ])
    }

    payload = {
        "step": int(step),
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
    }

    try:
        # Atomic save: write tmp then rename.
        torch.save(payload, tmp_path, _use_new_zipfile_serialization=(not use_legacy_serialization))
        os.replace(tmp_path, ckpt_path)

        if max_keep is not None and max_keep > 0:
            _cleanup_old_checkpoints(save_dir, max_keep)
    except Exception as e:
        # Cleanup partial tmp file to avoid corrupt checkpoints.
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise RuntimeError(
            f"Checkpoint save failed: {ckpt_path}. {e}. ({_disk_status(save_dir)})"
        )


def _find_latest_checkpoint(output_dir: str) -> Optional[str]:
    paths = glob.glob(os.path.join(output_dir, "ckpt_step*.pt"))
    if not paths:
        return None

    def step_of(p: str) -> int:
        m = re.search(r"ckpt_step(\d+)\.pt$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    paths.sort(key=step_of)
    return paths[-1]


def _load_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
) -> int:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    step = int(ckpt.get("step", 0))
    state = ckpt.get("model", {})
    if not isinstance(state, dict):
        raise ValueError(f"Invalid checkpoint format (model): {ckpt_path}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        print({"resume": ckpt_path, "unexpected_keys": unexpected[:10], "unexpected_count": len(unexpected)})
    if missing:
        print({"resume": ckpt_path, "missing_keys": missing[:10], "missing_count": len(missing)})

    if optimizer is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            print("Skip optimizer resume")
    return step


def save_best_checkpoint(
    output_dir: str,
    step: int,
    val_loss: float,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    use_legacy_serialization: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, "best.pt")
    tmp_path = ckpt_path + ".tmp"

    trainable_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if any(part in k for part in [
            "fem_module",
            "fem_projector",
            "freq_fusion",
            "ln_q",
            "ln_kv",
            "ln_out",
            "freq_gate",
            "freq_scale",
            "multi_head",
            "freq_attr_head",
            "text_projector",
        ])
    }

    payload = {
        "step": int(step),
        "val_loss": float(val_loss),
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, tmp_path, _use_new_zipfile_serialization=(not use_legacy_serialization))
    os.replace(tmp_path, ckpt_path)

    meta_path = os.path.join(output_dir, "best_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"step": int(step), "val_loss": float(val_loss)}, f, ensure_ascii=False, indent=2)


def _check_finite(name: str, tensor: torch.Tensor) -> None:
    if not torch.isfinite(tensor).all():
        t = tensor.detach().float()
        raise RuntimeError(
            f"Non-finite detected in {name}: "
            f"shape={tuple(tensor.shape)}, "
            f"min={float(t.min())}, max={float(t.max())}, mean={float(t.mean())}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/InternVL3_5-4B")
    parser.add_argument("--data_json", type=str, default="/root/autodl-tmp/swift/train-set/freq_metrics.json")
    parser.add_argument("--output_dir", type=str, default="/root/output/freq_pretrain")
    parser.add_argument(
        "--save_legacy",
        action="store_true",
        help="Use legacy torch serialization (non-zip). Useful on some filesystems.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a ckpt_step*.pt to resume from.",
    )
    parser.add_argument(
        "--auto_resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-resume from latest ckpt_step*.pt under output_dir if present.",
    )

    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--normalize_type", type=str, default="imagenet", choices=["imagenet", "clip", "siglip"])
    parser.add_argument("--pad2square", action="store_true")

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--fem_lr_mult",
        type=float,
        default=0.1,
        help="Learning-rate multiplier for fem_module parameters (smaller helps avoid NaNs).",
    )
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument(
        "--fem_grad_clip",
        type=float,
        default=0.5,
        help="Extra grad norm clip for fem_module parameters.",
    )
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument(
        "--max_keep",
        type=int,
        default=2,
        help="Max number of latest ckpt_step*.pt to keep (best.pt is stored separately).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--check_nan", action="store_true")
    parser.add_argument(
        "--check_grads",
        action="store_true",
        help="Sanity-check that at least one trainable parameter gets a finite gradient.",
    )
    parser.add_argument(
        "--detect_anomaly",
        action="store_true",
        help="Enable torch.autograd anomaly detection (slow, but pinpoints NaN/Inf backward ops).",
    )
    parser.add_argument("--enable_flash_attn", action="store_true")
    parser.add_argument(
        "--fp32_added_modules",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cast newly-added/trainable modules to fp32 for numerical stability (recommended when using bf16).",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        default="attn",
        choices=["mean", "attn"],
        help="Override multi_head pooling if the model supports it.",
    )
    parser.add_argument(
        "--freq_loss_weight",
        type=float,
        default=0.5,
        help="If >0 and model exposes freq_cls/freq head, add CE loss on FEM features.",
    )
    parser.add_argument(
        "--freq_loss_warmup_steps",
        type=int,
        default=50,
        help="Linearly warm up freq loss from 0 to freq_loss_weight over this many steps.",
    )
    parser.add_argument(
        "--train_freq_gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to train freq_gate.",
    )
    parser.add_argument(
        "--train_logit_scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to train multi_head.logit_scale.",
    )
    parser.add_argument(
        "--print_embed_shapes",
        action="store_true",
        help="Print text/image embedding shapes for sanity-check.",
    )

    # Stability / fusion controls
    parser.add_argument(
        "--fuse_l2norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="L2-normalize Q/K before cross-attention to bound logits.",
    )
    parser.add_argument(
        "--fuse_rmsnorm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="RMS-normalize fused residual before adding to vit_embeds.",
    )
    parser.add_argument(
        "--raise_on_nonfinite_vit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If True, raise when vit_embeds becomes non-finite (debug). If False, sanitize/revert and continue.",
    )
    parser.add_argument(
        "--freq_gate_init",
        type=float,
        default=0.05,
        help="Initial gate value after sigmoid (0~1). Example 0.05 -> logit≈-2.94.",
    )
    parser.add_argument(
        "--freq_gate_min",
        type=float,
        default=0.0,
        help="Clamp lower bound for sigmoid(gate) during fusion.",
    )
    parser.add_argument(
        "--freq_gate_max",
        type=float,
        default=1.0,
        help="Clamp upper bound for sigmoid(gate) during fusion.",
    )
    parser.add_argument(
        "--train_freq_scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to train model.freq_scale if present.",
    )
    parser.add_argument(
        "--scalar_lr_mult",
        type=float,
        default=0.05,
        help="LR multiplier for scalar params (freq_gate/logit_scale/freq_scale).",
    )
    parser.add_argument(
        "--gate_lr_mult",
        type=float,
        default=None,
        help="Optional override LR multiplier for freq_gate only (defaults to scalar_lr_mult).",
    )
    parser.add_argument(
        "--skip_on_error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip a batch on RuntimeError/NaN instead of aborting training.",
    )
    parser.add_argument(
        "--max_skips",
        type=int,
        default=50,
        help="Max number of skipped batches before aborting (only if skip_on_error).",
    )

    # Validation
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="Split ratio for validation set (0 disables validation).",
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=2000,
        help="Evaluate on validation set every N steps (only if val_ratio>0).",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_acc"],
        help="Which validation metric to select best.pt (val_acc uses val/acc_avg).",
    )

    # W&B
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project", type=str, default="freq_pretrain")
    parser.add_argument("--wandb_name", type=str, default="fem_stage1_multi_attr")
    args = parser.parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Choose one of --bf16 or --fp16")

    set_seed(args.seed)
    device = get_device()
    amp_dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)

    wandb_run = None
    if bool(args.wandb) and (wandb is not None):
        try:
            wandb_run = wandb.init(
                project=str(args.wandb_project),
                name=str(args.wandb_name),
                config={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in vars(args).items()},
            )
        except Exception as e:
            print({"wandb_disabled": True, "error": str(e)})
            wandb_run = None

    if args.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    # Tokenizer / Model
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    if not args.enable_flash_attn:
        # Vision side
        if hasattr(config, "vision_config") and hasattr(config.vision_config, "use_flash_attn"):
            config.vision_config.use_flash_attn = False
        # LLM side (just in case)
        if hasattr(config, "llm_config"):
            if hasattr(config.llm_config, "_attn_implementation"):
                config.llm_config._attn_implementation = "eager"
            if hasattr(config.llm_config, "attn_implementation"):
                config.llm_config.attn_implementation = "eager"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        config=config,
        torch_dtype=(amp_dtype if amp_dtype is not None else torch.float32),
        device_map=None,
    )
    model.to(device)

    # Ensure newly-added modules are properly initialized (avoid garbage params).
    init_added_modules(model)

    # Configure fusion behavior on the model side (read by extract_feature)
    setattr(model, "fuse_l2norm", bool(args.fuse_l2norm))
    setattr(model, "fuse_rmsnorm", bool(args.fuse_rmsnorm))
    setattr(model, "raise_on_nonfinite_vit", bool(args.raise_on_nonfinite_vit))
    setattr(model, "freq_gate_min", float(args.freq_gate_min))
    setattr(model, "freq_gate_max", float(args.freq_gate_max))

    # Optional: set pooling strategy for multi_head if supported
    if args.pooling is not None and hasattr(model, "multi_head"):
        if hasattr(model.multi_head, "pool_type"):
            model.multi_head.pool_type = args.pooling
        elif hasattr(model.multi_head, "pooling"):
            model.multi_head.pooling = args.pooling

    def _append_unique_params(dst: List[torch.nn.Parameter], src: List[torch.nn.Parameter]) -> List[torch.nn.Parameter]:
        seen = {id(p) for p in dst}
        for p in src:
            if id(p) not in seen:
                dst.append(p)
                seen.add(id(p))
        return dst

    # 训练参数配置：冻结 vision/llm，只训练新增模块
    trainable_params = configure_trainable_params(model)
    if args.fp32_added_modules:
        cast_added_modules_to_fp32(model)

    # gate / temperature: 初始化到合理值，但是否训练由参数控制
    if hasattr(model, "freq_gate") and isinstance(getattr(model, "freq_gate"), torch.nn.Parameter):
        p = float(args.freq_gate_init)
        p = max(1e-4, min(1.0 - 1e-4, p))
        gate_logit = float(np.log(p / (1.0 - p)))
        model.freq_gate.data = torch.tensor(gate_logit, device=model.freq_gate.device, dtype=model.freq_gate.dtype)
        model.freq_gate.requires_grad_(bool(args.train_freq_gate))
        if model.freq_gate.requires_grad:
            trainable_params = _append_unique_params(trainable_params, [model.freq_gate])

    if hasattr(model, "freq_scale") and isinstance(getattr(model, "freq_scale"), torch.nn.Parameter):
        model.freq_scale.requires_grad_(bool(args.train_freq_scale))
        if model.freq_scale.requires_grad:
            trainable_params = _append_unique_params(trainable_params, [model.freq_scale])
    if hasattr(model, "multi_head") and hasattr(model.multi_head, "logit_scale"):
        init_logit_scale = float(np.log(1 / 0.07))
        model.multi_head.logit_scale.data = torch.tensor(
            init_logit_scale,
            device=model.multi_head.logit_scale.device,
            dtype=model.multi_head.logit_scale.dtype,
        )
        model.multi_head.logit_scale.requires_grad_(bool(args.train_logit_scale))
        if model.multi_head.logit_scale.requires_grad:
            trainable_params = _append_unique_params(trainable_params, [model.multi_head.logit_scale])

    # 为稳定：冻结的子模块保持 eval（注意后面会调用 model.train()，需再次设置）
    if hasattr(model, "vision_model"):
        model.vision_model.eval()
    if hasattr(model, "language_model"):
        model.language_model.eval()

    # Dataset / Loader
    with open(args.data_json, "r", encoding="utf-8") as f:
        all_data = json.load(f)
    if not isinstance(all_data, list) or len(all_data) == 0:
        raise ValueError(f"Invalid dataset format: {args.data_json}")
    if args.max_samples is not None:
        all_data = all_data[: int(args.max_samples)]

    rng = random.Random(int(args.seed))
    rng.shuffle(all_data)

    val_ratio = float(args.val_ratio)
    val_ratio = max(0.0, min(0.5, val_ratio))
    if val_ratio > 0:
        split = int(len(all_data) * (1.0 - val_ratio))
        train_data = all_data[:split]
        val_data = all_data[split:]
    else:
        train_data = all_data
        val_data = []

    dataset = FreqMetricsDataset(
        json_path=args.data_json,
        image_size=args.image_size,
        is_train=True,
        normalize_type=args.normalize_type,
        pad2square=args.pad2square,
        max_samples=None,
        data=train_data,
        bins=None,
    )

    val_loader = None
    if val_ratio > 0 and len(val_data) > 0:
        val_dataset = FreqMetricsDataset(
            json_path=args.data_json,
            image_size=args.image_size,
            is_train=False,
            normalize_type=args.normalize_type,
            pad2square=args.pad2square,
            max_samples=None,
            data=val_data,
            bins=dataset.bins,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            collate_fn=collate_fn,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_fn,
    )

    @torch.no_grad()
    def evaluate() -> Dict[str, float]:
        if val_loader is None:
            return {"loss_total": float("nan"), "acc_avg": float("nan"), "acc_joint": float("nan")}

        was_training = model.training
        model.eval()
        if hasattr(model, "vision_model"):
            model.vision_model.eval()
        if hasattr(model, "language_model"):
            model.language_model.eval()

        total_loss = 0.0
        n = 0
        # aggregate accuracies (weighted by batch)
        acc_sum: Dict[str, float] = {f"acc_{a}": 0.0 for a in ATTRIBUTES}
        joint_sum = 0.0
        total_count = 0
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels_dict = {attr: batch[attr].to(device) for attr in ATTRIBUTES}

            bs = int(pixel_values.shape[0])

            autocast_enabled = (amp_dtype is not None and device.type == "cuda")
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=autocast_enabled):
                vit_embeds = model.extract_feature(pixel_values)
                with torch.autocast(device_type=device.type, enabled=False):
                    attr_outputs = model.multi_head(vit_embeds.float())
                loss, metrics = compute_multi_attribute_metrics(
                    attr_outputs=attr_outputs,
                    text_embeds_dict=_get_text_embeds_for_loss(),
                    labels_dict=labels_dict,
                    logit_scale=model.multi_head.logit_scale,
                )

                if args.freq_loss_weight is not None and args.freq_loss_weight > 0:
                    freq_cls = getattr(model, "_last_freq_cls", None)
                    if freq_cls is not None and hasattr(model, "freq_attr_head"):
                        with torch.autocast(device_type=device.type, enabled=False):
                            freq_loss = torch.tensor(0.0, device=loss.device)
                            for attr in ATTRIBUTES:
                                if attr in model.freq_attr_head:
                                    logits = model.freq_attr_head[attr](freq_cls.float())
                                    freq_loss = freq_loss + F.cross_entropy(logits, labels_dict[attr])
                        loss = loss + float(args.freq_loss_weight) * freq_loss

            total_loss += float(loss.detach().cpu())
            n += 1
            total_count += bs
            for a in ATTRIBUTES:
                acc_sum[f"acc_{a}"] += float(metrics.get(f"acc_{a}", 0.0)) * bs
            joint_sum += float(metrics.get("acc_joint", 0.0)) * bs
        if was_training:
            model.train()
            if hasattr(model, "vision_model"):
                model.vision_model.eval()
            if hasattr(model, "language_model"):
                model.language_model.eval()
        out: Dict[str, float] = {}
        out["loss_total"] = float(total_loss / max(1, n))
        # Convert back to means
        if total_count > 0:
            for a in ATTRIBUTES:
                out[f"acc_{a}"] = float(acc_sum[f"acc_{a}"] / float(total_count))
            out["acc_joint"] = float(joint_sum / float(total_count))
            out["acc_avg"] = float(sum(out[f"acc_{a}"] for a in ATTRIBUTES) / float(len(ATTRIBUTES)))
        else:
            for a in ATTRIBUTES:
                out[f"acc_{a}"] = float("nan")
            out["acc_joint"] = float("nan")
            out["acc_avg"] = float("nan")
        return out

    # 文本嵌入（冻结 LLM 生成）
    # 用InternVLChatModel 结构里 language_model 
    text_lm = model.language_model if hasattr(model, "language_model") else model

    # If text embedding dim != image head dim, optionally project text features
    expected_dim: Optional[int] = None
    if hasattr(model, "multi_head") and hasattr(model.multi_head, "attr_heads"):
        try:
            expected_dim = next(iter(model.multi_head.attr_heads.values())).out_features
        except Exception:
            expected_dim = None
    text_hidden_dim: Optional[int] = None
    if hasattr(text_lm, "config") and hasattr(text_lm.config, "hidden_size"):
        text_hidden_dim = int(text_lm.config.hidden_size)
    if expected_dim is not None and text_hidden_dim is not None and text_hidden_dim != expected_dim:
        if not hasattr(model, "text_projector"):
            model.text_projector = torch.nn.Linear(text_hidden_dim, expected_dim, bias=False).to(device)
            # make it trainable
            for p in model.text_projector.parameters():
                p.requires_grad = True
        # ensure included in trainable params
        trainable_params = _append_unique_params(trainable_params, list(model.text_projector.parameters()))

    text_embeds_dict = build_text_embeddings(
        lm=text_lm,
        tokenizer=tokenizer,
        device=device,
    )

    # Keep base embeddings (fp32, normalized)
    text_embeds_base = {k: v for k, v in text_embeds_dict.items()}

    def _get_text_embeds_for_loss() -> Dict[str, torch.Tensor]:
        if not hasattr(model, "text_projector"):
            return text_embeds_base
        proj = model.text_projector
        # If projector is frozen, we can compute once without grad
        if not any(p.requires_grad for p in proj.parameters()):
            out: Dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for attr in ATTRIBUTES:
                    v = proj(text_embeds_base[attr].float())
                    out[attr] = F.normalize(v, dim=-1)
            return out

        # Trainable projector: re-project each step to reflect updated weights
        out = {}
        for attr in ATTRIBUTES:
            v = proj(text_embeds_base[attr].float())
            out[attr] = F.normalize(v, dim=-1)
        return out

    if args.print_embed_shapes:
        for k, v in text_embeds_base.items():
            print({"text_embed": k, "shape": tuple(v.shape), "dtype": str(v.dtype)})
        if hasattr(model, "multi_head") and hasattr(model.multi_head, "attr_heads"):
            try:
                d = next(iter(model.multi_head.attr_heads.values())).out_features
                print({"image_head_dim": int(d)})
            except Exception:
                pass

    # Optimizer param groups:
    # - fem_module gets smaller lr by default (most likely to explode)
    # - scalars: allow overriding gate lr separately
    other_params: List[torch.nn.Parameter] = []
    fem_params: List[torch.nn.Parameter] = []
    gate_params: List[torch.nn.Parameter] = []
    scalar_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith("freq_gate") or name == "freq_gate":
            gate_params.append(p)
        elif name.endswith("multi_head.logit_scale"):
            scalar_params.append(p)
        elif name.endswith("freq_scale") or name == "freq_scale":
            scalar_params.append(p)
        elif name.startswith("fem_module."):
            fem_params.append(p)
        else:
            other_params.append(p)

    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if fem_params:
        param_groups.append({"params": fem_params, "lr": args.lr * float(args.fem_lr_mult), "weight_decay": args.weight_decay})
    if gate_params:
        gate_mult = float(args.scalar_lr_mult) if args.gate_lr_mult is None else float(args.gate_lr_mult)
        param_groups.append({"params": gate_params, "lr": args.lr * gate_mult, "weight_decay": 0.0})
    if scalar_params:
        param_groups.append({"params": scalar_params, "lr": args.lr * float(args.scalar_lr_mult), "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler(enabled=(args.fp16 and device.type == "cuda"))

    model.train()
    # model.train() 会递归切换所有子模块为 train，这里再次把冻结的大模块设为 eval。
    if hasattr(model, "vision_model"):
        model.vision_model.eval()
    if hasattr(model, "language_model"):
        model.language_model.eval()
    global_step = 0
    running_loss = 0.0
    # Resume logic (after optimizer/model are built)
    resume_path = None
    if args.resume_from_checkpoint:
        resume_path = args.resume_from_checkpoint
    elif args.auto_resume:
        resume_path = _find_latest_checkpoint(args.output_dir)
    if resume_path is not None and os.path.exists(resume_path):
        try:
            global_step = _load_checkpoint(resume_path, model=model, optimizer=optimizer, device=device)
            print({"resume": resume_path, "step": global_step})
        except Exception as e:
            print({"resume_failed": resume_path, "error": str(e)})

    print("Checkpoint loaded, entering training loop")

    best_val_loss = float("inf")
    best_val_acc = float("-inf")
    best_meta_path = os.path.join(args.output_dir, "best_meta.json")
    if os.path.exists(best_meta_path):
        try:
            with open(best_meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            best_val_loss = float(meta.get("val_loss", best_val_loss))
            best_val_acc = float(meta.get("val_acc", best_val_acc))
        except Exception:
            pass

    did_check_grads = False
    skipped_batches = 0
    fusion_applied_count = 0
    fusion_total_count = 0
    gate_grad_last = None

    # 简单 step-based 训练
    while global_step < args.max_steps:
        for batch in loader:
            # print("Before first forward")
            if global_step >= args.max_steps:
                break

            pixel_values = batch["pixel_values"].to(device)
            labels_dict = {attr: batch[attr].to(device) for attr in ATTRIBUTES}

            if args.check_nan:
                _check_finite("pixel_values", pixel_values)

            optimizer.zero_grad(set_to_none=True)

            autocast_enabled = (amp_dtype is not None and device.type == "cuda")
            try:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=autocast_enabled):
                    if args.check_nan and hasattr(model, "fem_module"):
                        # 与模型内部 FEM fp32 路径保持一致
                        model.fem_module = model.fem_module.float()
                        if hasattr(model, "fem_projector"):
                            model.fem_projector = model.fem_projector.float()
                        with torch.autocast(device_type=device.type, enabled=False):
                            if device.type == "cuda" and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
                                with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                                    freq_out_dbg = model.fem_module(pixel_values.float())
                            else:
                                freq_out_dbg = model.fem_module(pixel_values.float())
                        _check_finite("fem.F_tokens", freq_out_dbg["F_tokens"])
                        if hasattr(model, "fem_projector"):
                            _check_finite("fem.query", model.fem_projector(freq_out_dbg["F_tokens"]))

                    vit_embeds = model.extract_feature(pixel_values)
                    if args.check_nan:
                        _check_finite("vit_embeds", vit_embeds)

                    # Track fusion applied ratio if model exposes it
                    if hasattr(model, "_last_fusion_applied"):
                        fusion_total_count += 1
                        if bool(getattr(model, "_last_fusion_applied")):
                            fusion_applied_count += 1

                    # Heads are sensitive to bf16; compute in fp32 for stability.
                    with torch.autocast(device_type=device.type, enabled=False):
                        attr_outputs = model.multi_head(vit_embeds.float())
                    if args.check_nan:
                        for k, v in attr_outputs.items():
                            _check_finite(f"attr_outputs[{k}]", v)
                    loss, loss_dict = compute_multi_attribute_loss(
                        attr_outputs=attr_outputs,
                        text_embeds_dict=_get_text_embeds_for_loss(),
                        labels_dict=labels_dict,
                        logit_scale=model.multi_head.logit_scale,
                    )

                    # Optional frequency-branch supervision (CE on FEM cls)
                    if args.freq_loss_weight is not None and args.freq_loss_weight > 0:
                        freq_cls = None
                        if hasattr(model, "_last_freq_cls"):
                            freq_cls = getattr(model, "_last_freq_cls")
                        if freq_cls is not None and hasattr(model, "freq_attr_head"):
                            with torch.autocast(device_type=device.type, enabled=False):
                                freq_loss = torch.tensor(0.0, device=loss.device)
                                for attr in ATTRIBUTES:
                                    if attr in model.freq_attr_head:
                                        logits = model.freq_attr_head[attr](freq_cls.float())  # (B, 5)
                                        freq_loss = freq_loss + F.cross_entropy(logits, labels_dict[attr])
                            loss = loss + float(args.freq_loss_weight) * freq_loss
                            loss_dict["freq"] = float(freq_loss.detach().cpu())
                            if args.freq_loss_warmup_steps and args.freq_loss_warmup_steps > 0:
                                warm = min(1.0, float(global_step + 1) / float(args.freq_loss_warmup_steps))
                                # Recompute the additional term with warmup (keep logged raw freq_loss)
                                loss = loss - float(args.freq_loss_weight) * freq_loss + (float(args.freq_loss_weight) * warm) * freq_loss
            except RuntimeError as e:
                if not bool(args.skip_on_error):
                    raise
                skipped_batches += 1
                print({"skip_batch": True, "step": global_step, "skipped": skipped_batches, "error": str(e)[:500]})
                if skipped_batches >= int(args.max_skips):
                    raise RuntimeError(f"Too many skipped batches: {skipped_batches} >= {int(args.max_skips)}")
                continue
                            
            if args.check_nan:
                _check_finite("loss", loss)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if args.grad_clip is not None and args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                if args.fem_grad_clip is not None and args.fem_grad_clip > 0 and hasattr(model, "fem_module"):
                    torch.nn.utils.clip_grad_norm_(model.fem_module.parameters(), args.fem_grad_clip)
                if args.check_grads and (not did_check_grads):
                    num_finite = 0
                    num_total = 0
                    for p in trainable_params:
                        if p.grad is None:
                            continue
                        num_total += 1
                        if torch.isfinite(p.grad).all():
                            num_finite += 1
                    if num_total == 0 or num_finite == 0:
                        raise RuntimeError(
                            f"Gradient check failed: total_grad_params={num_total}, finite_grad_params={num_finite}"
                        )
                    did_check_grads = True
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip is not None and args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                if args.fem_grad_clip is not None and args.fem_grad_clip > 0 and hasattr(model, "fem_module"):
                    torch.nn.utils.clip_grad_norm_(model.fem_module.parameters(), args.fem_grad_clip)

                if args.check_nan and hasattr(model, "fem_module"):
                    # Catch non-finite FEM grads early (before optimizer step)
                    for n, p in model.fem_module.named_parameters():
                        if p.grad is None:
                            continue
                        if not torch.isfinite(p.grad).all():
                            raise RuntimeError(f"Non-finite grad in fem_module.{n}: dtype={p.grad.dtype}, shape={tuple(p.grad.shape)}")
                if args.check_grads and (not did_check_grads):
                    num_finite = 0
                    num_total = 0
                    for p in trainable_params:
                        if p.grad is None:
                            continue
                        num_total += 1
                        if torch.isfinite(p.grad).all():
                            num_finite += 1
                    if num_total == 0 or num_finite == 0:
                        raise RuntimeError(
                            f"Gradient check failed: total_grad_params={num_total}, finite_grad_params={num_finite}"
                        )
                    did_check_grads = True
                # Sanitize scalar grads to avoid NaN propagation
                for p in (gate_params + scalar_params):
                    if p.grad is not None and (not torch.isfinite(p.grad).all()):
                        p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                optimizer.step()

            if args.check_nan and hasattr(model, "fem_module"):
                # Verify FEM params stayed finite after the step
                for n, p in model.fem_module.named_parameters():
                    if not torch.isfinite(p.data).all():
                        raise RuntimeError(f"Non-finite param in fem_module.{n} after step: dtype={p.dtype}, shape={tuple(p.shape)}")

            # Clamp/sanitize scalar params after step for stability
            if hasattr(model, "freq_gate") and isinstance(getattr(model, "freq_gate"), torch.nn.Parameter):
                if model.freq_gate.requires_grad:
                    model.freq_gate.data = torch.nan_to_num(
                        model.freq_gate.data,
                        nan=-4.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp(min=-10.0, max=10.0)
            if hasattr(model, "multi_head") and hasattr(model.multi_head, "logit_scale"):
                if model.multi_head.logit_scale.requires_grad:
                    init_logit_scale = float(np.log(1 / 0.07))
                    model.multi_head.logit_scale.data = torch.nan_to_num(
                        model.multi_head.logit_scale.data,
                        nan=init_logit_scale,
                        posinf=init_logit_scale,
                        neginf=init_logit_scale,
                    ).clamp(min=-10.0, max=10.0)

            # freq_gate / logit_scale 在此脚本中固定不更新

            running_loss += float(loss.detach().cpu())
            global_step += 1

            if global_step % args.log_every == 0:
                avg_loss = running_loss / args.log_every
                running_loss = 0.0
                gate_val = float(model.freq_gate.detach().cpu()) if hasattr(model, "freq_gate") else None
                gate_sigmoid = None
                gate_effective = None
                gate_min = None
                gate_max = None
                if hasattr(model, "freq_gate") and isinstance(getattr(model, "freq_gate"), torch.nn.Parameter):
                    with torch.no_grad():
                        gate_sigmoid = float(torch.sigmoid(model.freq_gate.detach()).float().cpu())
                        gate_min = float(getattr(model, "freq_gate_min", 0.0))
                        gate_max = float(getattr(model, "freq_gate_max", 1.0))
                        gate_effective = gate_min + (gate_max - gate_min) * gate_sigmoid
                logit_scale_val = float(model.multi_head.logit_scale.detach().cpu())
                # Gate gradient norm (diagnose why gate isn't changing)
                gate_grad_norm = None
                if hasattr(model, "freq_gate") and isinstance(getattr(model, "freq_gate"), torch.nn.Parameter):
                    g = model.freq_gate.grad
                    if g is not None:
                        gate_grad_norm = float(g.detach().float().abs().mean().cpu())
                        gate_grad_last = gate_grad_norm
                fusion_rate = None
                if fusion_total_count > 0:
                    fusion_rate = float(fusion_applied_count / float(fusion_total_count))
                msg = {
                    "step": global_step,
                    "loss": avg_loss,
                    **{f"loss_{k}": v for k, v in loss_dict.items()},
                    "gate": gate_val,
                    "gate_sigmoid": gate_sigmoid,
                    "gate_effective": gate_effective,
                    "gate_min": gate_min,
                    "gate_max": gate_max,
                    "logit_scale": logit_scale_val,
                    "gate_grad_absmean": gate_grad_norm if gate_grad_norm is not None else gate_grad_last,
                    "fusion_rate": fusion_rate,
                    "skipped": int(skipped_batches),
                }
                print(msg)
                if wandb_run is not None:
                    wandb.log({
                        "train/total_loss": avg_loss,
                        **{f"train/loss_{k}": v for k, v in loss_dict.items()},
                        "train/gate": gate_val if gate_val is not None else 0.0,
                        "train/gate_sigmoid": gate_sigmoid if gate_sigmoid is not None else 0.0,
                        "train/gate_effective": gate_effective if gate_effective is not None else 0.0,
                        "train/gate_min": gate_min if gate_min is not None else 0.0,
                        "train/gate_max": gate_max if gate_max is not None else 1.0,
                        "train/logit_scale": logit_scale_val,
                        "train/gate_grad_absmean": gate_grad_norm if gate_grad_norm is not None else (gate_grad_last or 0.0),
                        "train/fusion_rate": fusion_rate if fusion_rate is not None else 0.0,
                        "train/skipped": int(skipped_batches),
                        "train/step": global_step,
                    }, step=global_step)

            if (val_loader is not None) and (args.eval_every is not None) and (args.eval_every > 0) and (global_step % args.eval_every == 0):
                val_metrics = evaluate()
                val_loss = float(val_metrics.get("loss_total", float("nan")))
                val_acc = float(val_metrics.get("acc_avg", float("nan")))
                print({"step": global_step, "val_loss": val_loss, "val_acc": val_acc, "val_acc_joint": float(val_metrics.get("acc_joint", float("nan")))})
                if wandb_run is not None:
                    wandb_payload = {"val/loss": val_loss, "val/acc_avg": val_acc, "val/acc_joint": float(val_metrics.get("acc_joint", 0.0))}
                    for a in ATTRIBUTES:
                        wandb_payload[f"val/acc_{a}"] = float(val_metrics.get(f"acc_{a}", 0.0))
                    wandb.log(wandb_payload, step=global_step)

                is_better = False
                if args.best_metric == "val_acc":
                    if val_acc > best_val_acc:
                        is_better = True
                else:
                    if val_loss < best_val_loss:
                        is_better = True

                if is_better:
                    best_val_loss = float(val_loss)
                    best_val_acc = float(val_acc)
                    save_best_checkpoint(
                        output_dir=args.output_dir,
                        step=global_step,
                        val_loss=best_val_loss,
                        model=model,
                        optimizer=optimizer,
                        use_legacy_serialization=bool(args.save_legacy),
                    )
                    # also refresh meta with both metrics
                    try:
                        with open(os.path.join(args.output_dir, "best_meta.json"), "w", encoding="utf-8") as f:
                            json.dump({"step": int(global_step), "val_loss": float(best_val_loss), "val_acc": float(best_val_acc)}, f, ensure_ascii=False, indent=2)
                    except Exception:
                        pass
                    print({"best_updated": True, "step": global_step, "best_val_loss": best_val_loss, "best_val_acc": best_val_acc, "best_metric": str(args.best_metric)})

            if global_step % args.save_every == 0:
                save_checkpoint(
                    args.output_dir,
                    global_step,
                    model,
                    optimizer,
                    use_legacy_serialization=bool(args.save_legacy),
                    max_keep=int(args.max_keep) if args.max_keep is not None else 1,
                )

    save_checkpoint(
        args.output_dir,
        global_step,
        model,
        optimizer,
        use_legacy_serialization=bool(args.save_legacy),
        max_keep=int(args.max_keep) if args.max_keep is not None else 1,
    )

    if wandb_run is not None:
        try:
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
