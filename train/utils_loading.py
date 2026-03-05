
import os
import torch
from typing import Dict, Any
from safetensors.torch import load_file
import logging

logger = logging.getLogger(__name__)

def _clean_and_map_checkpoint_keys(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Cleans up the 'dirty' keys from an incomplete merge_adapter save.
    Example mismatch:
        Checkpoint: 'language_model.base_model.model.model.layers.0.mlp.down_proj.base_layer.weight'
        Expected:   'language_model.model.layers.0.mlp.down_proj.weight'
    """
    new_dict = {}
    for k, v in state_dict.items():
        if "lora_" in k or "adapter_" in k:
            continue
            
        new_k = k
        # Fix language model prefix
        if "language_model.base_model.model." in new_k:
            new_k = new_k.replace("language_model.base_model.model.", "language_model.model.")
        elif "language_model.base_model." in new_k:
             new_k = new_k.replace("language_model.base_model.", "language_model.")
             
        # Fix vision model prefix
        if "vision_model.base_model.model." in new_k:
            new_k = new_k.replace("vision_model.base_model.model.", "vision_model.")
        elif "vision_model.base_model." in new_k:
            new_k = new_k.replace("vision_model.base_model.", "vision_model.")
            
        # Fix base_layer suffix from LoraLayer
        if "base_layer.weight" in new_k:
            new_k = new_k.replace(".base_layer.weight", ".weight")
        if "base_layer.bias" in new_k:
            new_k = new_k.replace(".base_layer.bias", ".bias")
            
        new_dict[new_k] = v
    return new_dict


def _load_model_weights_from_checkpoint(model, ckpt_path):
    """
    Manually loads weights from a directory containing .safetensors or .bin files,
    handling the key mapping for messy checkpoints.
    """
    
    logger.info(f"Manually loading and cleaning model weights from: {ckpt_path}")
    
    state_dict = {}
    # Try safetensors first
    safetensors_files = [f for f in os.listdir(ckpt_path) if f.endswith(".safetensors") and "model" in f and "adapter" not in f]
    if safetensors_files:
        safetensors_files.sort()
        for f in safetensors_files:
            path = os.path.join(ckpt_path, f)
            logger.info(f"Loading shard: {path}")
            shard = load_file(path)
            state_dict.update(shard)
    else:
        # Try bin
        bin_files = [f for f in os.listdir(ckpt_path) if f.endswith(".bin") and "pytorch_model" in f]
        if bin_files:
            bin_files.sort()
            for f in bin_files:
                path = os.path.join(ckpt_path, f)
                logger.info(f"Loading bin: {path}")
                shard = torch.load(path, map_location="cpu")
                state_dict.update(shard)
        else:
            logger.warning(f"No model weights found in {ckpt_path}")
            return

    if not state_dict:
        logger.warning("State dict is empty.")
        return

    # CLEAN KEYS
    clean_state_dict = _clean_and_map_checkpoint_keys(state_dict)
    
    # Load into model
    missing, unexpected = model.load_state_dict(clean_state_dict, strict=False)
    
    if missing:
        logger.info(f"Missing keys (after cleaning): {len(missing)}")
        if len(missing) < 20: 
            logger.info(f"Examples: {missing}")
        else:
            logger.info(f"Example missing: {missing[:5]}")
            
    if unexpected:
        logger.info(f"Unexpected keys (after cleaning): {len(unexpected)}")

    logger.info("Manual clean load complete.")
