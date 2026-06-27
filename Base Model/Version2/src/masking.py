from typing import Dict, Tuple

import torch


def resolve_masking_config(cfg: Dict) -> Dict:
    masking_cfg = dict(cfg.get("masking", {}))
    mode = str(masking_cfg.get("mode", "fixed_second_half"))
    visible_fraction = float(masking_cfg.get("visible_fraction", 0.5))
    loss_region = str(masking_cfg.get("loss_region", "masked_only"))

    if mode != "fixed_second_half":
        raise ValueError(f"Unsupported masking.mode '{mode}'. Only 'fixed_second_half' is supported.")
    if not 0.0 < visible_fraction < 1.0:
        raise ValueError(
            f"masking.visible_fraction must be strictly between 0 and 1, got {visible_fraction}."
        )
    if loss_region != "masked_only":
        raise ValueError(
            f"Unsupported masking.loss_region '{loss_region}'. Only 'masked_only' is supported."
        )

    return {
        "mode": mode,
        "visible_fraction": visible_fraction,
        "loss_region": loss_region,
    }


def resolve_visible_masked_chunks(num_chunks: int, visible_fraction: float) -> Tuple[int, int]:
    visible_chunks = int(round(num_chunks * visible_fraction))
    if abs((num_chunks * visible_fraction) - visible_chunks) > 1e-8:
        raise ValueError(
            f"visible_fraction={visible_fraction} does not produce an integer number of visible chunks "
            f"for num_chunks={num_chunks}."
        )
    masked_chunks = num_chunks - visible_chunks
    if visible_chunks <= 0 or masked_chunks <= 0:
        raise ValueError(
            f"Invalid visible/masked chunk split: visible={visible_chunks}, masked={masked_chunks}."
        )
    return visible_chunks, masked_chunks


def build_fixed_mask(
    *,
    batch_size: int,
    num_channels: int,
    num_chunks: int,
    visible_fraction: float,
    device: torch.device,
) -> torch.Tensor:
    visible_chunks, _ = resolve_visible_masked_chunks(num_chunks, visible_fraction)
    mask = torch.ones((batch_size, num_channels, num_chunks), dtype=torch.bool, device=device)
    mask[:, :, :visible_chunks] = False
    return mask


def _validate_uniform_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim != 3:
        raise ValueError(f"Expected mask with shape (B, C, num_chunks), got {tuple(mask.shape)}")
    reference = mask[0, 0]
    expanded_reference = reference.view(1, 1, -1).expand_as(mask)
    if not torch.equal(mask, expanded_reference):
        raise ValueError("Masked-region extraction requires the same chunk mask for every sample/channel.")
    return reference


def masked_chunk_indices(mask: torch.Tensor) -> torch.Tensor:
    reference = _validate_uniform_mask(mask)
    indices = torch.nonzero(reference, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError("Mask does not contain any masked chunks.")
    return indices


def select_masked_chunk_region(eeg: torch.Tensor, chunk_size: int, mask: torch.Tensor) -> torch.Tensor:
    if eeg.ndim != 3:
        raise ValueError(f"Expected EEG tensor with shape (B, C, T), got {tuple(eeg.shape)}")
    batch_size, num_channels, signal_length = eeg.shape
    if signal_length % chunk_size != 0:
        raise ValueError(
            f"signal_length={signal_length} must be divisible by chunk_size={chunk_size} for masked selection."
        )
    num_chunks = signal_length // chunk_size
    if mask.shape != (batch_size, num_channels, num_chunks):
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} does not match EEG chunk layout {(batch_size, num_channels, num_chunks)}."
        )

    indices = masked_chunk_indices(mask)
    eeg_chunks = eeg.view(batch_size, num_channels, num_chunks, chunk_size)
    masked = eeg_chunks[:, :, indices, :]
    return masked.reshape(batch_size, num_channels, indices.numel() * chunk_size)


def masking_metadata(*, signal_length: int, chunk_size: int, visible_fraction: float) -> Dict:
    if signal_length % chunk_size != 0:
        raise ValueError(
            f"signal_length={signal_length} must be divisible by chunk_size={chunk_size}."
        )
    num_chunks = signal_length // chunk_size
    visible_chunks, masked_chunks = resolve_visible_masked_chunks(num_chunks, visible_fraction)
    return {
        "signal_length_samples": signal_length,
        "chunk_size_samples": chunk_size,
        "num_chunks": num_chunks,
        "visible_fraction": visible_fraction,
        "visible_chunks": visible_chunks,
        "masked_chunks": masked_chunks,
        "visible_samples": visible_chunks * chunk_size,
        "masked_samples": masked_chunks * chunk_size,
        "metric_region": "masked_second_half",
    }
