# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn.functional as F
import transformers
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging
from transformers import LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, Qwen3MoeForCausalLM

from .configuration_internvl_chat import InternVLChatConfig
from .conversation import get_conv_template
from .modeling_intern_vit import InternVisionModel, has_flash_attn
from .FEM import FrequencyEncoderModule  # Added FEM import

logger = logging.get_logger(__name__)


def version_cmp(v1, v2, op='eq'):
    import operator

    from packaging import version
    op_func = getattr(operator, op)
    return op_func(version.parse(v1), version.parse(v2))

class MultiAttributeHead(nn.Module):
    def __init__(self, hidden_dim, proj_dim=None, pool_type: str = 'mean'):
        super().__init__()

        if proj_dim is None:
            proj_dim = hidden_dim

        self.proj_dim = int(proj_dim)
        self.pool_type = pool_type

        # Learnable attention pooling query (used when pool_type='attn')
        self.pool_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        self.shared_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim)
        )

        self.attr_heads = nn.ModuleDict({
            "sharpness": nn.Linear(proj_dim, proj_dim),
            "texture": nn.Linear(proj_dim, proj_dim),
            "brightness": nn.Linear(proj_dim, proj_dim),
            "contrast": nn.Linear(proj_dim, proj_dim),
        })

        # CLIP风格temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, vit_embeds):
        """
        vit_embeds: (B, N, C)
        """

        # Pooling is a common place where 0 * inf can create NaNs.
        # Do pooling in fp32 and sanitize/clamp inputs for numerical stability.
        vit = vit_embeds.float()
        vit = torch.nan_to_num(vit, nan=0.0, posinf=1e4, neginf=-1e4)
        vit = vit.clamp(min=-1e4, max=1e4)

        if self.pool_type == 'attn':
            # Single-query attention pooling
            q = self.pool_query.expand(vit.size(0), -1, -1).float()  # (B, 1, C)
            q = torch.nan_to_num(q, nan=0.0, posinf=1e4, neginf=-1e4)
            logits = (vit * q).sum(dim=-1)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            logits = logits.clamp(min=-50.0, max=50.0)
            attn = torch.softmax(logits, dim=-1).unsqueeze(-1)  # (B, N, 1)
            attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
            pooled = (attn * vit).sum(dim=1)  # (B, C)
        else:
            # mean pooling (default)
            pooled = vit.mean(dim=1)  # (B, C)

        # Numerical stabilization: normalize scale of pooled features and sanitize
        pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        pooled = F.layer_norm(pooled, (pooled.shape[-1],))

        shared_feat = self.shared_proj(pooled)
        shared_feat = torch.nan_to_num(shared_feat, nan=0.0, posinf=0.0, neginf=0.0)
        shared_feat = F.normalize(shared_feat, dim=-1, eps=1e-6)

        outputs = {}
        for attr, head in self.attr_heads.items():
            feat = head(shared_feat)
            feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
            feat = F.normalize(feat, dim=-1, eps=1e-6)
            outputs[attr] = feat  # (B, D)

        return outputs

class InternVLChatModel(PreTrainedModel):
    config_class = InternVLChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _supports_flash_attn_2 = True
    supports_gradient_checkpointing = True
    _no_split_modules = [
        "InternVisionModel",
        "Qwen3DecoderLayer",
    ]

    # support transformers 4.51.+
    _tp_plan = ''

    def __init__(self, config: InternVLChatConfig, vision_model=None, language_model=None, use_flash_attn=True):
        super().__init__(config)

        assert version_cmp(transformers.__version__, '4.37.0', 'ge')
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2))
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False
        config.llm_config._attn_implementation = 'flash_attention_2' if use_flash_attn else 'eager'

        logger.info(f'num_image_token: {self.num_image_token}')
        logger.info(f'ps_version: {self.ps_version}')
        if vision_model is not None:
            self.vision_model = vision_model
        else:
            self.vision_model = InternVisionModel(config.vision_config)
        if language_model is not None:
            self.language_model = language_model
        else:
            architecture: str = config.llm_config.architectures[0]
            if architecture == 'LlamaForCausalLM':
                self.language_model = LlamaForCausalLM(config.llm_config)
            elif architecture == 'Qwen2ForCausalLM':
                self.language_model = Qwen2ForCausalLM(config.llm_config)
            elif architecture == 'Qwen3MoeForCausalLM':
                self.language_model = Qwen3MoeForCausalLM(config.llm_config)
            elif architecture == 'Qwen3ForCausalLM':
                self.language_model = Qwen3ForCausalLM(config.llm_config)
            else:
                raise NotImplementedError(f'{architecture} is not implemented.')

        # Enable LLM LoRA if requested by config.
        # Checkpoints produced by training with LoRA contain weights like
        # `language_model.base_model.model...base_layer.weight` and `...lora_A/B...`.
        # If we don't wrap the LLM with PEFT here, loading those checkpoints will
        # lead to massive missing/uninitialized weights.
        if getattr(config, 'use_llm_lora', 0):
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except Exception as e:
                raise ImportError(
                    "LoRA checkpoint detected (config.use_llm_lora > 0) but `peft` is not available. "
                    "Please install peft in the current environment, e.g. `pip install peft`."
                ) from e

            lora_r = int(getattr(config, 'use_llm_lora', 0))
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=max(1, lora_r * 2),
                lora_dropout=0.0,
                bias='none',
                task_type=TaskType.CAUSAL_LM,
                target_modules=[
                    'q_proj', 'k_proj', 'v_proj', 'o_proj',
                    'gate_proj', 'up_proj', 'down_proj',
                ],
            )
            self.language_model = get_peft_model(self.language_model, lora_config)

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size

        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )

        # --- FEM Integration ---
        fem_embed_dim = 256
        # Calculate FEM patch size so that FEM tokens align with downsampled visual tokens
        # Typically 14 / 0.5 = 28
        fem_patch_size = int(self.patch_size / self.downsample_ratio)
        
        self.fem_module = FrequencyEncoderModule(
            patch_size=fem_patch_size,
            embed_dim=fem_embed_dim,
            depth=2, 
            heads=8
        )
        
        # Project FEM features to LLM dimension for fusion
        self.fem_projector = nn.Linear(fem_embed_dim, llm_hidden_size)
        
        # Cross Attention Fusion
        # Query: FEM (projected), Key: Visual, Value: Visual
        self.freq_fusion = nn.MultiheadAttention(
            embed_dim=llm_hidden_size,
            num_heads=16,  # 8 or 16 depending on hidden size divisor
            batch_first=True
        )

        self.ln_q = nn.LayerNorm(llm_hidden_size)
        self.ln_kv = nn.LayerNorm(llm_hidden_size)

        # Fusion output scaling (trainable). Kept small at init for stability.
        self.freq_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        # 可学习门控（logit），初始化为较小但非零的 sigmoid 值，保证初期不破坏结构且可反传到 FEM
        # sigmoid(-4) ≈ 0.018
        self.freq_gate = nn.Parameter(torch.tensor(-4.0))

        # 可选：额外残差后归一化
        self.ln_out = nn.LayerNorm(llm_hidden_size)
        # -----------------------
        self.multi_head = MultiAttributeHead(hidden_dim=llm_hidden_size)

        # Cache latest FEM outputs for auxiliary supervision
        self._last_freq_tokens = None
        self._last_freq_cls = None

        # Optional frequency classification head (per-attribute 5-way)
        self.freq_attr_head = nn.ModuleDict({
            "sharpness": nn.Linear(fem_embed_dim, 5),
            "texture": nn.Linear(fem_embed_dim, 5),
            "brightness": nn.Linear(fem_embed_dim, 5),
            "contrast": nn.Linear(fem_embed_dim, 5),
        })

        self.img_context_token_id = None
        self.conv_template = get_conv_template(self.template)
        self.system_message = self.conv_template.system_message

    def forward(
            self,
            pixel_values: torch.FloatTensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            image_flags: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        vit_embeds = self.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)

        # if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
        #     print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.img_context_token_id)
        try:
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
        except Exception as e:
            vit_embeds = vit_embeds.reshape(-1, C)
            print(f'warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, '
                  f'vit_embeds.shape={vit_embeds.shape}')
            n_token = min(selected.sum(), vit_embeds.size(0))
            input_embeds[selected][:n_token] = input_embeds[selected][:n_token] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = outputs.logits

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        if self.ps_version == 'v1':
            warnings.warn("In ps_version 'v1', the height and width have not been swapped back, "
                          'which results in a transposed image.')
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)

        # Keep a finite baseline in case fusion produces non-finite outputs.
        vit_embeds_fp32_base = vit_embeds.float()
        if not torch.isfinite(vit_embeds_fp32_base).all():
            logger.warning("Non-finite vit_embeds before FEM fusion. Sanitizing.")
            vit_embeds_fp32_base = torch.nan_to_num(vit_embeds_fp32_base, nan=0.0, posinf=0.0, neginf=0.0)
        vit_embeds_fp32_base = vit_embeds_fp32_base.clamp(min=-1e4, max=1e4)
        vit_embeds = vit_embeds_fp32_base.to(dtype=vit_embeds.dtype)

        # --- FEM Loop ---
        # 1. Get Frequency Features
        # pixel_values: (B, 3, H, W)
        # Track whether fusion was applied this forward (for debugging/metrics)
        self._last_fusion_applied = False
        try:
            # 确保 FEM 相关模块在 fp32 下运行（避免 autocast 关闭时 dtype 不一致）
            if next(self.fem_module.parameters()).dtype != torch.float32:
                self.fem_module = self.fem_module.float()
                self.fem_projector = self.fem_projector.float()
                self.ln_q = self.ln_q.float()
                self.ln_kv = self.ln_kv.float()
                self.ln_out = self.ln_out.float()
                self.freq_fusion = self.freq_fusion.float()
                self.freq_gate.data = self.freq_gate.data.float()

            # FEM(FFT/Transformer) 在半精度/flash SDP 下更容易出现 NaN，这里强制用 fp32 + math SDP
            with torch.autocast(device_type=pixel_values.device.type, enabled=False):
                if pixel_values.is_cuda and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        freq_output = self.fem_module(pixel_values.float())
                else:
                    freq_output = self.fem_module(pixel_values.float())
            freq_tokens = freq_output['F_tokens']  # shape: (B, N, fem_embed_dim)
            freq_cls = freq_output.get('F_cls', None)
            if freq_cls is None:
                freq_cls = freq_tokens.mean(dim=1)

            # expose for external losses (keep gradients)
            self._last_freq_tokens = freq_tokens
            self._last_freq_cls = freq_cls
            
            # 2. Project to LLM Dimension
            freq_query = self.fem_projector(freq_tokens) # (B, N, llm_hidden_size)

            # 3. Cross Attention Fusion
            # Query = Frequency Features (guiding extraction)
            # Key/Value = Visual Features (context)
            # Output replaces visual features
            
            # Verify sequence length match just in case
            if freq_query.shape[1] == vit_embeds.shape[1]:
                # 为避免 bf16 数值问题，LN/Attention 使用 fp32 计算
                freq_query_fp32 = freq_query.float()
                vit_embeds_fp32 = vit_embeds_fp32_base  # already finite/clamped

                # Sanitize inputs (critical: attention can explode if q/k contain NaN/Inf)
                freq_query_fp32 = torch.nan_to_num(freq_query_fp32, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=-1e4, max=1e4)
                vit_embeds_fp32 = torch.nan_to_num(vit_embeds_fp32, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=-1e4, max=1e4)

                freq_query_norm = self.ln_q(freq_query_fp32)
                vit_embeds_norm = self.ln_kv(vit_embeds_fp32)

                # Optional: L2-normalize q/k to bound attention logits.
                # (Enabled by default; can be disabled by setting model.fuse_l2norm = False)
                if getattr(self, "fuse_l2norm", True):
                    freq_query_norm = F.normalize(freq_query_norm, dim=-1, eps=1e-6)
                    vit_embeds_norm = F.normalize(vit_embeds_norm, dim=-1, eps=1e-6)

                if vit_embeds_norm.is_cuda and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
                    # 避免 flash/mem_efficient SDP 在某些 dtype/shape 下产生非有限值
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        fused_fp32, _ = self.freq_fusion(
                            query=freq_query_norm,
                            key=vit_embeds_norm,
                            value=vit_embeds_norm
                        )
                else:
                    fused_fp32, _ = self.freq_fusion(
                        query=freq_query_norm,
                        key=vit_embeds_norm,
                        value=vit_embeds_norm
                    )

                if not torch.isfinite(fused_fp32).all():
                    logger.warning("Non-finite fused_embeds in FEM Fusion. Skipping fusion for this batch.")
                else:
                    fused_fp32 = torch.nan_to_num(fused_fp32, nan=0.0, posinf=0.0, neginf=0.0)

                    # Optional: RMS-normalize fused output to avoid rare large residual spikes.
                    if getattr(self, "fuse_rmsnorm", True):
                        rms = fused_fp32.pow(2).mean(dim=-1, keepdim=True).sqrt()
                        fused_fp32 = fused_fp32 / (rms + 1e-6)

                    fused_fp32 = fused_fp32 * self.freq_scale.float()

                    gate_sigmoid = torch.sigmoid(self.freq_gate).float()
                    gate_min = float(getattr(self, "freq_gate_min", 0.0))
                    gate_max = float(getattr(self, "freq_gate_max", 1.0))
                    # Bounded-sigmoid gate: keeps gradient everywhere (unlike clamp)
                    gate = gate_min + (gate_max - gate_min) * gate_sigmoid

                    vit_embeds_fp32 = vit_embeds_fp32 + gate * fused_fp32
                    vit_embeds = self.ln_out(vit_embeds_fp32).to(dtype=vit_embeds.dtype)
                    self._last_fusion_applied = True
            else:
                # Fallback if dimensions mismatch due to padding/crop differences in rare edge cases
                # Just ignore fusion or interpolate
                logger.warning(f"Shape mismatch in FEM Fusion: FEM {freq_query.shape}, Visual {vit_embeds.shape}. Skipping Fusion.")
        except Exception as e:
            logger.warning(f"Error in FEM computation: {e}. Skipping Fusion.")
            self._last_freq_tokens = None
            self._last_freq_cls = None
        # ----------------
        if not torch.isfinite(vit_embeds).all():
            msg = (
                f"vit_embeds non-finite after FEM fusion: "
                f"min={float(torch.nan_to_num(vit_embeds).min())}, "
                f"max={float(torch.nan_to_num(vit_embeds).max())}"
            )
            if getattr(self, "raise_on_nonfinite_vit", False):
                raise RuntimeError(msg)
            logger.warning(msg + "; reverting to sanitized baseline and continuing.")
            vit_embeds = vit_embeds_fp32_base.to(dtype=vit_embeds.dtype)

        return vit_embeds

    def batch_chat(self, tokenizer, pixel_values, questions, generation_config, num_patches_list=None,
                   history=None, return_history=False, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
                   IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, image_counts=None):
        if history is not None or return_history:
            print('Now multi-turn chat is not supported in batch_chat.')
            raise NotImplementedError

        if image_counts is not None:
            num_patches_list = image_counts
            print('Warning: `image_counts` is deprecated. Please use `num_patches_list` instead.')

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f'dynamic ViT batch size: {image_bs}')

        queries = []
        for idx, num_patches in enumerate(num_patches_list):
            question = questions[idx]
            if pixel_values is not None and '<image>' not in question:
                question = '<image>\n' + question
            template = get_conv_template(self.template)
            template.system_message = self.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
            queries.append(query)

        tokenizer.padding_side = 'left'
        model_inputs = tokenizer(queries, return_tensors='pt', padding=True)
        input_ids = model_inputs['input_ids'].to(self.device)
        attention_mask = model_inputs['attention_mask'].to(self.device)
        # Use the model's real EOS plus template separator as additional stop.
        eos_ids = []
        if tokenizer.eos_token_id is not None:
            eos_ids.append(int(tokenizer.eos_token_id))
        sep_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
        if sep_id is not None and int(sep_id) not in eos_ids:
            eos_ids.append(int(sep_id))
        if eos_ids:
            generation_config['eos_token_id'] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        if 'pad_token_id' not in generation_config or generation_config.get('pad_token_id') is None:
            generation_config['pad_token_id'] = tokenizer.eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        responses = tokenizer.batch_decode(generation_output, skip_special_tokens=True)
        responses = [response.split(template.sep.strip())[0].strip() for response in responses]
        return responses

    def chat(self, tokenizer, pixel_values, question, generation_config, history=None, return_history=False,
             num_patches_list=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
             verbose=False):

        if history is None and pixel_values is not None and '<image>' not in question:
            question = '<image>\n' + question

        if num_patches_list is None:
            num_patches_list = [pixel_values.shape[0]] if pixel_values is not None else []
        assert pixel_values is None or len(pixel_values) == sum(num_patches_list)

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        template = get_conv_template(self.template)
        template.system_message = self.system_message
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

        history = [] if history is None else history
        for (old_question, old_answer) in history:
            template.append_message(template.roles[0], old_question)
            template.append_message(template.roles[1], old_answer)
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f'dynamic ViT batch size: {image_bs}')

        for num_patches in num_patches_list:
            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)

        model_inputs = tokenizer(query, return_tensors='pt')
        input_ids = model_inputs['input_ids'].to(self.device)
        attention_mask = model_inputs['attention_mask'].to(self.device)
        eos_ids = []
        if tokenizer.eos_token_id is not None:
            eos_ids.append(int(tokenizer.eos_token_id))
        if eos_token_id is not None and int(eos_token_id) not in eos_ids:
            eos_ids.append(int(eos_token_id))
        if eos_ids:
            generation_config['eos_token_id'] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        if 'pad_token_id' not in generation_config or generation_config.get('pad_token_id') is None:
            generation_config['pad_token_id'] = tokenizer.eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        response = tokenizer.batch_decode(generation_output, skip_special_tokens=True)[0]
        response = response.split(template.sep.strip())[0].strip()
        history.append((question, response))
        if return_history:
            return response, history
        else:
            query_to_print = query.replace(IMG_CONTEXT_TOKEN, '')
            query_to_print = query_to_print.replace(f'{IMG_START_TOKEN}{IMG_END_TOKEN}', '<image>')
            if verbose:
                print(query_to_print, response)
            return response

    @torch.no_grad()
    def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            output_hidden_states: Optional[bool] = None,
            **generate_kwargs,
    ) -> torch.LongTensor:

        assert self.img_context_token_id is not None
        if pixel_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = (input_ids == self.img_context_token_id)
            assert selected.sum() != 0
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)

            input_embeds = input_embeds.reshape(B, N, C)
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)

        outputs = self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=True,
            **generate_kwargs,
        )

        return outputs

    @property
    def lm_head(self):
        return self.language_model.get_output_embeddings()

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        return self.language_model.set_input_embeddings(value)

    def set_output_embeddings(self, value):
        return self.language_model.set_output_embeddings(value)
