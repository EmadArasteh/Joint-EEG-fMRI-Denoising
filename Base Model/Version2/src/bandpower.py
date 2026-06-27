from typing import Dict, List, Optional, Tuple

import torch

from .masking import select_masked_chunk_region

# 4 bands requested by user
BANDS: List[Tuple[str, float, float]] = [
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
]


def band_names() -> List[str]:
    return [name for name, _, _ in BANDS]


def band_power_features(eeg: torch.Tensor, sample_rate_hz: float, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute log band-power features for EEG batches.

    Args:
        eeg: Tensor of shape (B, C, T)
        sample_rate_hz: sampling rate in Hz
    Returns:
        Tensor of shape (B, 4) in order theta, alpha, beta, gamma
    """
    if eeg.ndim != 3:
        raise ValueError(f"Expected EEG tensor with shape (B, C, T), got {tuple(eeg.shape)}")

    bsz, _, time_len = eeg.shape
    if time_len < 2:
        raise ValueError("EEG window length must be >= 2")

    # Remove per-window mean to reduce DC leakage.
    eeg = eeg - eeg.mean(dim=-1, keepdim=True)

    fft = torch.fft.rfft(eeg, dim=-1)
    psd = (fft.real.pow(2) + fft.imag.pow(2)) / float(time_len)
    freqs = torch.fft.rfftfreq(time_len, d=1.0 / float(sample_rate_hz)).to(eeg.device)

    features = []
    for _, low_hz, high_hz in BANDS:
        mask = (freqs >= low_hz) & (freqs < high_hz)
        if mask.any():
            # Mean over frequency bins then channels -> one value per sample.
            band_p = psd[..., mask].mean(dim=-1).mean(dim=1)
        else:
            band_p = torch.zeros(bsz, device=eeg.device, dtype=eeg.dtype)
        features.append(torch.log1p(torch.clamp_min(band_p, eps)))

    return torch.stack(features, dim=-1)


def band_errors(
    recon_eeg: torch.Tensor,
    real_eeg: torch.Tensor,
    sample_rate_hz: float,
    *,
    chunk_mask: Optional[torch.Tensor] = None,
    chunk_size: Optional[int] = None,
    loss_region: str = "all",
) -> Dict[str, torch.Tensor]:
    """Return total MSE loss and per-band absolute errors (B,4)."""
    if loss_region == "masked_only":
        if chunk_mask is None or chunk_size is None:
            raise ValueError("chunk_mask and chunk_size are required when loss_region='masked_only'.")
        recon_eeg = select_masked_chunk_region(recon_eeg, chunk_size, chunk_mask)
        real_eeg = select_masked_chunk_region(real_eeg, chunk_size, chunk_mask)
    elif loss_region != "all":
        raise ValueError(f"Unsupported loss_region '{loss_region}'.")

    recon_bp = band_power_features(recon_eeg, sample_rate_hz)
    real_bp = band_power_features(real_eeg, sample_rate_hz)

    diff = recon_bp - real_bp
    mse = diff.pow(2).mean()
    abs_err = diff.abs()

    return {
        "loss": mse,
        "abs_err": abs_err,
        "recon_bp": recon_bp,
        "real_bp": real_bp,
    }
