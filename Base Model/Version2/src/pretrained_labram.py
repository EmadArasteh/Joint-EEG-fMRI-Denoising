import os
from typing import Dict, Tuple

import torch


def _load_labram_state_dict(labram_dir: str) -> Dict[str, torch.Tensor]:
    """Load LaBraM weights from a local Hugging Face snapshot folder.

    We prefer `model.safetensors` when available, and fall back to `pytorch_model.bin`.
    """
    safetensors_path = os.path.join(labram_dir, "model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        return load_file(safetensors_path, device="cpu")

    pt_path = os.path.join(labram_dir, "pytorch_model.bin")
    if os.path.isfile(pt_path):
        return torch.load(pt_path, map_location="cpu")

    raise FileNotFoundError(
        f"Could not find LaBraM weights in {labram_dir}. Expected model.safetensors or pytorch_model.bin"
    )


def _normalize_state_prefix(state: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    """If state keys use a prefix (e.g. 'encoder.'), return a dict with that prefix stripped."""
    if not prefix.endswith("."):
        prefix = prefix + "."
    if not any(k.startswith(prefix) for k in state):
        return state
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def init_eeg_encoder_from_labram(
    eeg_encoder: torch.nn.Module,
    labram_dir: str,
    *,
    strict_shapes: bool = True,
) -> Tuple[int, int]:
    """Initialize an `EEGEncoder`'s Transformer blocks from LaBraM weights.

    This is a *partial* initialization that copies matching parameters:
      - blocks.{i}.attn.qkv.{weight,bias}
      - blocks.{i}.attn.proj.{weight,bias}
      - blocks.{i}.norm{1,2}.{weight,bias}
      - blocks.{i}.mlp.fc1 <- blocks.{i}.mlp.0
      - blocks.{i}.mlp.fc2 <- blocks.{i}.mlp.2
      - norm.{weight,bias}

    It intentionally ignores LaBraM-specific parameters (e.g., gamma_1/gamma_2, q_norm/k_norm,
    cls/pos/temporal embeddings) because your `EEGEncoder` has a different patching/masking scheme.

    Returns:
        (n_copied, n_skipped)
    """
    state = _load_labram_state_dict(labram_dir)
    # Support HuggingFace-style checkpoints where encoder weights are under "encoder."
    if "norm.weight" not in state and any(k.startswith("encoder.") for k in state):
        state = _normalize_state_prefix(state, "encoder")

    def _copy(dst: torch.Tensor, src: torch.Tensor) -> bool:
        if strict_shapes and tuple(dst.shape) != tuple(src.shape):
            return False
        if dst.shape != src.shape:
            return False
        dst.data.copy_(src.data)
        return True

    n_copied = 0
    n_skipped = 0

    # Final norm
    for name in ("weight", "bias"):
        src_k = f"norm.{name}"
        dst_k = f"norm.{name}"
        if src_k in state and hasattr(eeg_encoder, "norm") and hasattr(eeg_encoder.norm, name):
            if _copy(getattr(eeg_encoder.norm, name), state[src_k]):
                n_copied += 1
            else:
                n_skipped += 1

    # Blocks
    if not hasattr(eeg_encoder, "blocks"):
        raise ValueError("eeg_encoder must have a .blocks ModuleList")

    for i, blk in enumerate(eeg_encoder.blocks):
        # attn qkv/proj
        mapping = {
            f"blocks.{i}.attn.qkv.weight": (blk.attn.qkv, "weight"),
            f"blocks.{i}.attn.qkv.bias": (blk.attn.qkv, "bias"),
            f"blocks.{i}.attn.proj.weight": (blk.attn.proj, "weight"),
            f"blocks.{i}.attn.proj.bias": (blk.attn.proj, "bias"),
            f"blocks.{i}.norm1.weight": (blk.norm1, "weight"),
            f"blocks.{i}.norm1.bias": (blk.norm1, "bias"),
            f"blocks.{i}.norm2.weight": (blk.norm2, "weight"),
            f"blocks.{i}.norm2.bias": (blk.norm2, "bias"),
            # LaBraM uses mlp.0 / mlp.2 (Linear/GELU/Linear)
            f"blocks.{i}.mlp.0.weight": (blk.mlp.fc1, "weight"),
            f"blocks.{i}.mlp.0.bias": (blk.mlp.fc1, "bias"),
            f"blocks.{i}.mlp.2.weight": (blk.mlp.fc2, "weight"),
            f"blocks.{i}.mlp.2.bias": (blk.mlp.fc2, "bias"),
        }

        for src_key, (dst_mod, dst_attr) in mapping.items():
            if src_key not in state:
                n_skipped += 1
                continue
            if not hasattr(dst_mod, dst_attr):
                n_skipped += 1
                continue
            if _copy(getattr(dst_mod, dst_attr), state[src_key]):
                n_copied += 1
            else:
                n_skipped += 1

    return n_copied, n_skipped
