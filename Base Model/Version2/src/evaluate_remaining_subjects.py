import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None
import numpy as np
import torch
import yaml
from tqdm import tqdm

if __package__ is None or __package__ == "":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bandpower import BANDS, band_errors
from src.create_loader import load_datasets
from src.masking import build_fixed_mask, masking_metadata, resolve_masking_config
from src.model import EEGfMRITransformerModel


BAND_NAMES = [name for name, _, _ in BANDS]


def _require_matplotlib() -> None:
    if plt is None:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting in evaluate_remaining_subjects.py. "
            "Install it in the active venv (e.g., `pip install matplotlib`)."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _abs_path(project_root: str, maybe_rel: Optional[str]) -> Optional[str]:
    if not maybe_rel:
        return None
    return maybe_rel if os.path.isabs(maybe_rel) else os.path.join(project_root, maybe_rel)


def _resolve_runtime_path(feature_root: str, maybe_rel: str) -> str:
    if os.path.isabs(maybe_rel):
        return maybe_rel
    local_path = os.path.normpath(os.path.join(feature_root, maybe_rel))
    legacy_path = os.path.normpath(os.path.join(os.path.dirname(feature_root), maybe_rel))
    if os.path.exists(local_path) or not os.path.exists(legacy_path):
        return local_path
    return legacy_path



def _discover_subjects_from_processed(save_dir: str) -> List[str]:
    eeg_subjects = set()
    fmri_subjects = set()
    for fname in os.listdir(save_dir):
        if fname.endswith("_eeg_dataset.pkl"):
            eeg_subjects.add(fname.replace("_eeg_dataset.pkl", ""))
        elif fname.endswith("_fmri_dataset.pkl"):
            fmri_subjects.add(fname.replace("_fmri_dataset.pkl", ""))
    return sorted(eeg_subjects.intersection(fmri_subjects))


def _build_model_from_config(cfg: Dict, project_root: str) -> EEGfMRITransformerModel:
    fmri_cfg, eeg_cfg, decoder_cfg, recon_cfg = (
        cfg["fmri"],
        cfg["eeg"],
        cfg["decoder"],
        cfg["reconstruction"],
    )
    return EEGfMRITransformerModel(
        fmri_img_size=(fmri_cfg["height"], fmri_cfg["width"], fmri_cfg["depth"], fmri_cfg["time"]),
        fmri_patch_size=tuple(fmri_cfg["patch_size"]),
        fmri_in_channels=fmri_cfg["channels"],
        fmri_embed_dim=fmri_cfg["embed_dim"],
        fmri_aggregate_patches=fmri_cfg["aggregate_patches"],
        fmri_aggregation_method=fmri_cfg["aggregation_method"],
        fmri_num_heads=fmri_cfg["num_heads"],
        fmri_num_layers=fmri_cfg["num_layers"],
        fmri_dropout=fmri_cfg["dropout"],
        fmri_use_patch_tokens=bool(fmri_cfg.get("use_patch_tokens", True)),
        fmri_pretrained_checkpoint_dir=_abs_path(project_root, fmri_cfg.get("pretrained_checkpoint_dir")),
        fmri_pretrained_target_hw=tuple(fmri_cfg.get("pretrained_target_hw", (128, 256))),
        fmri_pretrained_num_frames=int(fmri_cfg.get("pretrained_num_frames", 16)),
        fmri_pretrained_t_patch_size=int(fmri_cfg.get("pretrained_t_patch_size", 2)),
        fmri_pretrained_patch_size=int(fmri_cfg.get("pretrained_patch_size", 16)),
        fmri_pretrained_voxel_selection=str(fmri_cfg.get("pretrained_voxel_selection", "linspace")),
        fmri_pretrained_freeze=bool(fmri_cfg.get("pretrained_freeze", True)),
        eeg_signal_length=eeg_cfg["signal_length"],
        eeg_chunk_size=eeg_cfg["chunk_size"],
        eeg_num_channels=eeg_cfg["channels"],
        eeg_embed_dim=eeg_cfg["embed_dim"],
        eeg_depth=eeg_cfg["depth"],
        eeg_num_heads=eeg_cfg["num_heads"],
        eeg_mlp_ratio=eeg_cfg["mlp_ratio"],
        eeg_drop_rate=eeg_cfg["drop_rate"],
        eeg_attn_drop_rate=eeg_cfg["attn_drop_rate"],
        eeg_drop_path_rate=eeg_cfg["drop_path_rate"],
        eeg_mask_ratio=float(eeg_cfg.get("mask_ratio", 0.0)),
        eeg_pretrained_labram_dir=_abs_path(project_root, eeg_cfg.get("pretrained_labram_dir")),
        eeg_pretrained_strict_shapes=bool(eeg_cfg.get("pretrained_strict_shapes", True)),
        decoder_embed_dim=decoder_cfg["embed_dim"],
        decoder_num_heads=decoder_cfg["num_heads"],
        decoder_num_layers=decoder_cfg["num_layers"],
        decoder_mlp_ratio=decoder_cfg["mlp_ratio"],
        decoder_drop_rate=decoder_cfg["drop_rate"],
        decoder_attn_drop_rate=decoder_cfg["attn_drop_rate"],
        decoder_drop_path_rate=decoder_cfg["drop_path_rate"],
        decoder_masked_weight=decoder_cfg["masked_weight"],
        reconstruction_chunk_size=recon_cfg["chunk_size"],
        reconstruction_num_channels=recon_cfg["num_channels"],
    )


def _build_half_visible_eeg_mask(
    model: EEGfMRITransformerModel,
    eeg: torch.Tensor,
    masking_cfg: Dict,
) -> torch.Tensor:
    """Expose the first half of chunks and mask the second half for evaluation."""
    batch_size, num_channels, _ = eeg.shape
    num_chunks = int(model.eeg_encoder.num_chunks)
    return build_fixed_mask(
        batch_size=batch_size,
        num_channels=num_channels,
        num_chunks=num_chunks,
        visible_fraction=float(masking_cfg["visible_fraction"]),
        device=eeg.device,
    )


def _choose_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_cfg)


def _resolve_run_name(cfg: Dict, cli_run_name: Optional[str]) -> Optional[str]:
    run_name = cli_run_name or cfg.get("run_name")
    if run_name is None or not str(run_name).strip():
        return None
    return str(run_name).strip()


def _validate_batch_sampling_rate(actual_hz: float, expected_hz: float) -> None:
    if not np.isclose(actual_hz, expected_hz, atol=1e-6):
        raise RuntimeError(
            f"Expected EEG sampling rate {expected_hz:.6f} Hz, but batch uses {actual_hz:.6f} Hz. "
            "Rebuild processed_datasets with the fixed sampling-rate preprocessing step."
        )


def _resolve_checkpoint_path(
    *,
    feature_root: str,
    cfg: Dict,
    cli_run_name: Optional[str],
    cli_checkpoint: Optional[str],
) -> Tuple[str, str]:
    if cli_checkpoint:
        ckpt_path = _resolve_runtime_path(feature_root, cli_checkpoint)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        run_name = _resolve_run_name(cfg, cli_run_name)
        if run_name is None:
            marker = f"{os.sep}Results{os.sep}runs{os.sep}"
            if marker in ckpt_path:
                run_name = ckpt_path.split(marker, 1)[1].split(os.sep, 1)[0]
            else:
                run_name = "adhoc_checkpoint"
        return ckpt_path, run_name

    run_name = _resolve_run_name(cfg, cli_run_name)
    if run_name is None:
        raise RuntimeError(
            "Evaluation requires an explicit checkpoint path or run name. "
            "Pass '--checkpoint <path>' or '--run-name <name>', or set config.yaml 'run_name'."
        )

    best_path = os.path.join(feature_root, "Results", "runs", run_name, "train", "best_model.pth")
    final_path = os.path.join(feature_root, "Results", "runs", run_name, "train", "final_model.pth")
    if os.path.isfile(best_path):
        return best_path, run_name
    if os.path.isfile(final_path):
        return final_path, run_name
    raise FileNotFoundError(
        f"No checkpoint found for run '{run_name}'. Expected {best_path} or {final_path}."
    )


def _load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> str:
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    return ckpt_path


# Max samples to collect for scatter plots (real vs recon per band).
MAX_SAMPLES_FOR_SCATTER = 500
# Max subjects/samples to show in by-subject and by-sample figure grids.
MAX_SUBJECTS_IN_GRID = 12
MAX_SAMPLES_IN_GRID = 12


def _evaluate_subjects(
    model: torch.nn.Module,
    subject_ids: List[str],
    save_dir: str,
    batch_size: int,
    device: torch.device,
    sample_rate_hz: float,
    masking_cfg: Dict,
    max_batches_per_subject: int = None,
) -> Tuple[Dict, Dict, Dict[str, Dict], List[Dict], np.ndarray, np.ndarray]:
    """
    Returns:
        stats: {"aggregate": ..., "subjects": ...}
        split_summary: mean real/reconstructed band powers across the full split
        subject_samples: dict subject_id -> {"real_bp": (4,), "recon_bp": (4,)} aggregated over subject samples
        samples_for_grid: list of first N samples for by-sample plots
        all_real_bp: (N, 4) for scatter
        all_recon_bp: (N, 4) for scatter

    Evaluation uses the same first-half-visible / second-half-masked pattern as training.
    Band-power statistics are computed on the masked second half only.
    """
    model.eval()
    params = {"batch_size": batch_size}

    subject_stats = {}
    all_abs_err = [[] for _ in BAND_NAMES]
    subject_samples = {}
    samples_for_grid = []
    list_real_bp = []
    list_recon_bp = []
    split_real_bp = []
    split_recon_bp = []

    with torch.no_grad():
        for subject_id in subject_ids:
            loader = load_datasets(subject_id, save_dir, params, shuffle=False)
            subj_abs_err = [[] for _ in BAND_NAMES]
            subject_real_bp = []
            subject_recon_bp = []

            pbar = tqdm(loader, desc=f"Evaluating {subject_id}", leave=False)
            for batch_idx, batch in enumerate(pbar):
                if max_batches_per_subject is not None and batch_idx >= max_batches_per_subject:
                    break

                fmri = batch["fmri"].to(device)
                eeg = batch["eeg"].to(device)
                eeg_fs = batch.get("eeg_fs")
                eeg_mask = _build_half_visible_eeg_mask(model, eeg, masking_cfg)
                recon, _ = model(fmri, eeg, create_masks=True, eeg_masks=eeg_mask)
                sr_hz = float(eeg_fs[0].item()) if eeg_fs is not None else float(sample_rate_hz)
                _validate_batch_sampling_rate(sr_hz, float(sample_rate_hz))
                stats = band_errors(
                    recon,
                    eeg,
                    sr_hz,
                    chunk_mask=eeg_mask,
                    chunk_size=int(model.decoder.chunk_size),
                    loss_region=str(masking_cfg["loss_region"]),
                )
                abs_err = stats["abs_err"].cpu().numpy()  # (B,4)
                real_bp = stats["real_bp"].cpu().numpy()   # (B,4)
                recon_bp = stats["recon_bp"].cpu().numpy() # (B,4)

                for i in range(len(BAND_NAMES)):
                    vals = abs_err[:, i].tolist()
                    subj_abs_err[i].extend(vals)
                    all_abs_err[i].extend(vals)
                subject_real_bp.extend(real_bp.tolist())
                subject_recon_bp.extend(recon_bp.tolist())
                split_real_bp.extend(real_bp.tolist())
                split_recon_bp.extend(recon_bp.tolist())

                # Collect samples for by-sample grid and scatter (up to caps)
                for b in range(real_bp.shape[0]):
                    if len(samples_for_grid) < MAX_SAMPLES_IN_GRID:
                        samples_for_grid.append({
                            "subject_id": subject_id,
                            "real_bp": real_bp[b].tolist(),
                            "recon_bp": recon_bp[b].tolist(),
                        })
                    if len(list_real_bp) < MAX_SAMPLES_FOR_SCATTER:
                        list_real_bp.append(real_bp[b])
                        list_recon_bp.append(recon_bp[b])

            per_band = {}
            n_samples = len(subj_abs_err[0]) if subj_abs_err else 0
            for i, band in enumerate(BAND_NAMES):
                arr = subj_abs_err[i]
                per_band[f"{band}_mae_mean"] = float(np.mean(arr)) if arr else float("nan")
                per_band[f"{band}_mae_std"] = float(np.std(arr)) if arr else float("nan")

            subject_stats[subject_id] = {
                "n_samples": n_samples,
                **per_band,
            }
            if subject_real_bp:
                subject_samples[subject_id] = {
                    "real_bp": np.mean(np.asarray(subject_real_bp, dtype=np.float64), axis=0).tolist(),
                    "recon_bp": np.mean(np.asarray(subject_recon_bp, dtype=np.float64), axis=0).tolist(),
                    "n_samples": n_samples,
                }

    aggregate = {
        "n_subjects": len(subject_ids),
        "n_samples_total": len(all_abs_err[0]) if all_abs_err else 0,
    }
    for i, band in enumerate(BAND_NAMES):
        arr = all_abs_err[i]
        aggregate[f"{band}_mae_mean"] = float(np.mean(arr)) if arr else float("nan")
        aggregate[f"{band}_mae_std"] = float(np.std(arr)) if arr else float("nan")

    all_real_bp = np.array(list_real_bp, dtype=np.float64) if list_real_bp else np.zeros((0, len(BAND_NAMES)))
    all_recon_bp = np.array(list_recon_bp, dtype=np.float64) if list_recon_bp else np.zeros((0, len(BAND_NAMES)))

    # Per-band correlation (real vs reconstructed)
    for i, band in enumerate(BAND_NAMES):
        if all_real_bp.shape[0] >= 2:
            r = np.corrcoef(all_real_bp[:, i], all_recon_bp[:, i])[0, 1]
            aggregate[f"{band}_corr"] = float(r) if not np.isnan(r) else float("nan")
        else:
            aggregate[f"{band}_corr"] = float("nan")

    split_summary = None
    if split_real_bp:
        split_summary = {
            "subject_id": "mean across split",
            "real_bp": np.mean(np.asarray(split_real_bp, dtype=np.float64), axis=0).tolist(),
            "recon_bp": np.mean(np.asarray(split_recon_bp, dtype=np.float64), axis=0).tolist(),
        }

    return (
        {"aggregate": aggregate, "subjects": subject_stats},
        split_summary,
        subject_samples,
        samples_for_grid,
        all_real_bp,
        all_recon_bp,
    )


def _plot_summary(
    train_sample: Dict,
    test_sample: Dict,
    train_stats: Dict,
    test_stats: Dict,
    out_path: str,
    *,
    sample_rate_hz: float,
    mask_meta: Dict,
) -> None:
    if train_sample is None or test_sample is None:
        raise RuntimeError("Cannot plot summary: missing sample data for train or test.")

    train_agg = train_stats["aggregate"]
    test_agg = test_stats["aggregate"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    x = np.arange(len(BAND_NAMES))
    width = 0.35

    ax = axes[0, 0]
    ax.bar(x - width / 2, train_sample["real_bp"], width, label="Real")
    ax.bar(x + width / 2, train_sample["recon_bp"], width, label="Reconstructed")
    ax.set_xticks(x, [b.title() for b in BAND_NAMES])
    ax.set_ylabel("log(1 + power)")
    ax.set_title("Train split mean band powers (masked second half)")
    ax.legend()

    ax = axes[0, 1]
    ax.bar(x - width / 2, test_sample["real_bp"], width, label="Real")
    ax.bar(x + width / 2, test_sample["recon_bp"], width, label="Reconstructed")
    ax.set_xticks(x, [b.title() for b in BAND_NAMES])
    ax.set_ylabel("log(1 + power)")
    ax.set_title("Test split mean band powers (masked second half)")
    ax.legend()

    ax = axes[1, 0]
    train_means = [train_agg[f"{b}_mae_mean"] for b in BAND_NAMES]
    test_means = [test_agg[f"{b}_mae_mean"] for b in BAND_NAMES]
    train_stds = [train_agg[f"{b}_mae_std"] for b in BAND_NAMES]
    test_stds = [test_agg[f"{b}_mae_std"] for b in BAND_NAMES]
    ax.bar(x - width / 2, train_means, width, yerr=train_stds, capsize=4, label="Train")
    ax.bar(x + width / 2, test_means, width, yerr=test_stds, capsize=4, label="Test")
    ax.set_xticks(x, [b.title() for b in BAND_NAMES])
    ax.set_title("Per-band reconstruction error (MAE, masked second half)")
    ax.set_ylabel("Absolute error")
    ax.legend(loc="upper left")

    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        "Evaluation summary",
        "Metric region: masked second half only",
        f"Sampling rate: {sample_rate_hz:.3f} Hz",
        (
            "Window: "
            f"{mask_meta['signal_length_samples']} samples, "
            f"{mask_meta['num_chunks']} chunks of {mask_meta['chunk_size_samples']}"
        ),
        (
            "Split: "
            f"{mask_meta['visible_chunks']} visible chunks / "
            f"{mask_meta['masked_chunks']} masked chunks"
        ),
        "",
        f"Train subjects: {train_agg['n_subjects']}",
        f"Train samples: {train_agg['n_samples_total']}",
    ]
    for b in BAND_NAMES:
        mae = train_agg.get(f"{b}_mae_mean", float("nan"))
        std = train_agg.get(f"{b}_mae_std", float("nan"))
        corr = train_agg.get(f"{b}_corr", float("nan"))
        lines.append(f"Train {b.title()} MAE: {mae:.6f} +/- {std:.6f}  r: {corr:.4f}")
    lines.extend([
        "",
        f"Test subjects: {test_agg['n_subjects']}",
        f"Test samples: {test_agg['n_samples_total']}",
    ])
    for b in BAND_NAMES:
        mae = test_agg.get(f"{b}_mae_mean", float("nan"))
        std = test_agg.get(f"{b}_mae_std", float("nan"))
        corr = test_agg.get(f"{b}_corr", float("nan"))
        lines.append(f"Test {b.title()} MAE: {mae:.6f} +/- {std:.6f}  r: {corr:.4f}")

    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=11, family="monospace")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_real_vs_recon_by_subject(
    subject_samples: Dict[str, Dict],
    split_name: str,
    out_path: str,
    max_subjects: int = MAX_SUBJECTS_IN_GRID,
) -> None:
    """One subplot per subject: bar chart of mean real vs reconstructed band powers."""
    subjects = list(subject_samples.keys())[:max_subjects]
    if not subjects:
        return
    n = len(subjects)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    x = np.arange(len(BAND_NAMES))
    width = 0.35
    for idx, subject_id in enumerate(subjects):
        ax = axes[idx]
        d = subject_samples[subject_id]
        real = np.array(d["real_bp"])
        recon = np.array(d["recon_bp"])
        ax.bar(x - width / 2, real, width, label="Real")
        ax.bar(x + width / 2, recon, width, label="Reconstructed")
        ax.set_xticks(x, [b.title() for b in BAND_NAMES])
        ax.set_ylabel("log(1 + power)")
        n_samples = d.get("n_samples")
        title = f"{subject_id}" if n_samples is None else f"{subject_id} (n={n_samples})"
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    for j in range(len(subjects), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(
        f"Real vs reconstructed mean band powers by subject ({split_name}, masked second half)",
        fontsize=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_real_vs_recon_by_sample(
    samples: List[Dict],
    split_name: str,
    out_path: str,
) -> None:
    """One subplot per sample: bar chart real vs reconstructed band powers."""
    if not samples:
        return
    n = len(samples)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    x = np.arange(len(BAND_NAMES))
    width = 0.35
    for idx, s in enumerate(samples):
        ax = axes[idx]
        real = np.array(s["real_bp"])
        recon = np.array(s["recon_bp"])
        ax.bar(x - width / 2, real, width, label="Real")
        ax.bar(x + width / 2, recon, width, label="Recon")
        ax.set_xticks(x, [b.title() for b in BAND_NAMES])
        ax.set_ylabel("log(1 + power)")
        ax.set_title(f"Sample {idx + 1} ({s['subject_id']})")
        ax.legend(loc="upper right", fontsize=7)
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(
        f"Real vs reconstructed band powers by sample ({split_name}, masked second half)",
        fontsize=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _corr_real_recon(real_bp: np.ndarray, recon_bp: np.ndarray, band_names: List[str]) -> List[float]:
    """Per-band Pearson r (real vs reconstructed). Returns list of length len(band_names)."""
    out = []
    for i in range(len(band_names)):
        if real_bp.shape[0] >= 2:
            r = np.corrcoef(real_bp[:, i], recon_bp[:, i])[0, 1]
            out.append(float(r) if not np.isnan(r) else float("nan"))
        else:
            out.append(float("nan"))
    return out


def _plot_real_vs_recon_scatter(
    real_bp: np.ndarray,
    recon_bp: np.ndarray,
    band_names: List[str],
    out_path: str,
    title_prefix: str = "",
) -> None:
    """Four subplots (one per band): scatter real (x) vs reconstructed (y) with diagonal line and correlation."""
    if real_bp.size == 0 or recon_bp.size == 0:
        return
    corrs = _corr_real_recon(real_bp, recon_bp, band_names)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    for i, band in enumerate(band_names):
        ax = axes[i]
        r = real_bp[:, i]
        rec = recon_bp[:, i]
        ax.scatter(r, rec, alpha=0.4, s=12, c="steelblue", edgecolors="none")
        lo = min(r.min(), rec.min())
        hi = max(r.max(), rec.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="y = x")
        ax.set_xlabel(f"Real {band.title()} log(1+power)")
        ax.set_ylabel(f"Reconstructed {band.title()} log(1+power)")
        cr = corrs[i]
        title = f"{band.title()}  r = {cr:.4f}" if not np.isnan(cr) else band.title()
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_aspect("equal", adjustable="box")
    suffix = f"{title_prefix}, masked second half" if title_prefix else "masked second half"
    fig.suptitle(f"Real vs reconstructed band power ({suffix})", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_real_vs_recon_scatter_combined(
    train_real: np.ndarray,
    train_recon: np.ndarray,
    test_real: np.ndarray,
    test_recon: np.ndarray,
    band_names: List[str],
    out_path: str,
) -> None:
    """Four subplots: scatter real vs recon with Train and Test (remaining subjects) in distinct colors; show correlation per split."""
    if (train_real.size == 0 and test_real.size == 0):
        return
    train_corrs = _corr_real_recon(train_real, train_recon, band_names) if train_real.size > 0 else [float("nan")] * len(band_names)
    test_corrs = _corr_real_recon(test_real, test_recon, band_names) if test_real.size > 0 else [float("nan")] * len(band_names)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    # Explicit colors: Train = blue, Test (remaining) = orange
    for i, band in enumerate(band_names):
        ax = axes[i]
        if train_real.size > 0:
            ax.scatter(
                train_real[:, i], train_recon[:, i],
                alpha=0.35, s=10, c="#1f77b4", label="Train (training subjects)", edgecolors="none",
            )
        if test_real.size > 0:
            ax.scatter(
                test_real[:, i], test_recon[:, i],
                alpha=0.35, s=10, c="#ff7f0e", label="Test (remaining subjects)", edgecolors="none",
            )
        all_r = []
        all_rec = []
        if train_real.size > 0:
            all_r.extend(train_real[:, i])
            all_rec.extend(train_recon[:, i])
        if test_real.size > 0:
            all_r.extend(test_real[:, i])
            all_rec.extend(test_recon[:, i])
        lo = min(all_r)
        hi = max(all_r)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="y = x")
        ax.set_xlabel(f"Real {band.title()} log(1+power)")
        ax.set_ylabel(f"Reconstructed {band.title()} log(1+power)")
        tr, te = train_corrs[i], test_corrs[i]
        parts = []
        if not np.isnan(tr):
            parts.append(f"Train r={tr:.3f}")
        if not np.isnan(te):
            parts.append(f"Test r={te:.3f}")
        title = f"{band.title()}" + (f"  ({', '.join(parts)})" if parts else "")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7)
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(
        "Real vs reconstructed band power: Train vs Test (masked second half)",
        fontsize=11,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _relative_band_power(bp_log: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Convert log(1+power) band values to relative power per sample.
    """
    power = np.expm1(bp_log)
    power = np.clip(power, a_min=0.0, a_max=None)
    totals = np.sum(power, axis=1, keepdims=True)
    totals = np.clip(totals, a_min=eps, a_max=None)
    return power / totals


def _plot_real_vs_recon_scatter_test_relative(
    test_real_bp: np.ndarray,
    test_recon_bp: np.ndarray,
    band_names: List[str],
    out_path: str,
) -> None:
    """
    Two subplots (alpha, gamma): scatter of relative band power real (x) vs reconstructed (y)
    for test split only.
    """
    if test_real_bp.size == 0 or test_recon_bp.size == 0:
        return

    required_bands = ["alpha", "gamma"]
    missing = [b for b in required_bands if b not in band_names]
    if missing:
        return

    real_rel = _relative_band_power(test_real_bp)
    recon_rel = _relative_band_power(test_recon_bp)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, band in zip(axes, required_bands):
        i = band_names.index(band)
        x = real_rel[:, i]
        y = recon_rel[:, i]
        ax.scatter(x, y, alpha=0.4, s=12, c="#ff7f0e", edgecolors="none")

        lo = float(min(np.min(x), np.min(y)))
        hi = float(max(np.max(x), np.max(y)))
        if np.isclose(lo, hi):
            lo, hi = 0.0, 1.0
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="y = x")

        corr = float("nan")
        if x.shape[0] >= 2:
            r = np.corrcoef(x, y)[0, 1]
            corr = float(r) if not np.isnan(r) else float("nan")

        ax.set_xlabel(f"Real {band.title()} / Total power")
        ax.set_ylabel(f"Reconstructed {band.title()} / Total power")
        title = f"{band.title()} relative"
        if not np.isnan(corr):
            title += f"  r = {corr:.4f}"
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.set_aspect("equal", adjustable="box")

    fig.suptitle(
        "Real vs reconstructed scatter (Test - relative band power, masked second half)",
        fontsize=12,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained run on remaining subjects using the masked second-half prediction region."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name under Results/runs/<run_name>. If omitted, config.yaml 'run_name' is used.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path override. If provided, it takes precedence over run-name resolution.",
    )
    parser.add_argument(
        "--max-batches-per-subject",
        type=int,
        default=None,
        help="Optional cap for number of batches evaluated per subject.",
    )
    args = parser.parse_args()

    feature_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parent_root = os.path.dirname(feature_root)
    local_config = os.path.join(feature_root, "config.yaml")
    parent_config = os.path.join(parent_root, "config.yaml")
    config_path = local_config if os.path.isfile(local_config) else parent_config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"Using config: {config_path}")

    set_seed(cfg.get("seed", 42))
    device = _choose_device(cfg.get("device", "auto"))
    sample_rate_hz = float(
        cfg.get("bandpower_sampling_rate_hz", cfg.get("eeg", {}).get("fixed_sampling_rate_hz", 500.0))
    )
    masking_cfg = resolve_masking_config(cfg)
    mask_meta = masking_metadata(
        signal_length=int(cfg["eeg"]["signal_length"]),
        chunk_size=int(cfg["eeg"]["chunk_size"]),
        visible_fraction=float(masking_cfg["visible_fraction"]),
    )
    print(f"Using device: {device}")
    print(f"Band-power sampling rate: {sample_rate_hz:.3f} Hz")
    print(
        "[masking] "
        f"visible_chunks={mask_meta['visible_chunks']} "
        f"masked_chunks={mask_meta['masked_chunks']} "
        f"visible_samples={mask_meta['visible_samples']} "
        f"masked_samples={mask_meta['masked_samples']}"
    )

    save_dir = _resolve_runtime_path(feature_root, cfg["save_dir"])

    all_subjects = _discover_subjects_from_processed(save_dir)
    train_subjects = list(cfg["subject_id"])
    eval_subject_id = cfg.get("eval_subject_id")
    exclude_subjects = set(train_subjects)
    if eval_subject_id is not None:
        exclude_subjects.add(eval_subject_id)
    test_subjects = sorted([s for s in all_subjects if s not in exclude_subjects])

    if not train_subjects:
        raise RuntimeError("Training subject list in config.yaml is empty.")
    if not test_subjects:
        raise RuntimeError("No remaining (non-training) subjects found in processed datasets.")

    print(f"Detected subjects in processed datasets: {all_subjects}")
    print(f"Train subjects (from config): {train_subjects}")
    print(f"Test subjects (remaining): {test_subjects}")

    model = _build_model_from_config(cfg, project_root=feature_root).to(device)
    ckpt_path, run_name = _resolve_checkpoint_path(
        feature_root=feature_root,
        cfg=cfg,
        cli_run_name=args.run_name,
        cli_checkpoint=args.checkpoint,
    )
    ckpt_path = _load_checkpoint(model, ckpt_path, device)
    print(f"Run name: {run_name}")
    print(f"Loaded checkpoint: {ckpt_path}")

    batch_size = int(cfg["batch_size"])
    (
        train_stats,
        train_sample,
        train_subject_samples,
        train_samples_for_grid,
        train_real_bp,
        train_recon_bp,
    ) = _evaluate_subjects(
        model=model,
        subject_ids=train_subjects,
        save_dir=save_dir,
        batch_size=batch_size,
        device=device,
        sample_rate_hz=sample_rate_hz,
        masking_cfg=masking_cfg,
        max_batches_per_subject=args.max_batches_per_subject,
    )
    (
        test_stats,
        test_sample,
        test_subject_samples,
        test_samples_for_grid,
        test_real_bp,
        test_recon_bp,
    ) = _evaluate_subjects(
        model=model,
        subject_ids=test_subjects,
        save_dir=save_dir,
        batch_size=batch_size,
        device=device,
        sample_rate_hz=sample_rate_hz,
        masking_cfg=masking_cfg,
        max_batches_per_subject=args.max_batches_per_subject,
    )

    out_dir = os.path.join(feature_root, "Results", "runs", run_name, "evaluation_remaining_subjects")
    os.makedirs(out_dir, exist_ok=True)

    summary_json_path = os.path.join(out_dir, "train_vs_test_bandpower_stats.json")
    summary_figure_path = os.path.join(out_dir, "train_vs_test_bandpower_summary.png")

    payload = {
        "checkpoint": ckpt_path,
        "run_name": run_name,
        "band_names": BAND_NAMES,
        "sample_rate_hz": sample_rate_hz,
        "masking": {
            **masking_cfg,
            **mask_meta,
        },
        "evaluation_eeg_visibility": "first_half_visible_second_half_masked",
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "train_stats": train_stats,
        "test_stats": test_stats,
    }
    with open(summary_json_path, "w") as f:
        json.dump(payload, f, indent=2)

    _require_matplotlib()
    _plot_summary(
        train_sample,
        test_sample,
        train_stats,
        test_stats,
        summary_figure_path,
        sample_rate_hz=sample_rate_hz,
        mask_meta=mask_meta,
    )

    # Real vs reconstructed: by subject (one panel per subject, first sample)
    _plot_real_vs_recon_by_subject(
        train_subject_samples, "train", os.path.join(out_dir, "real_vs_recon_by_subject_train.png")
    )
    _plot_real_vs_recon_by_subject(
        test_subject_samples, "test", os.path.join(out_dir, "real_vs_recon_by_subject_test.png")
    )

    # Real vs reconstructed: by sample (first N samples, one panel per sample)
    _plot_real_vs_recon_by_sample(
        train_samples_for_grid, "train", os.path.join(out_dir, "real_vs_recon_by_sample_train.png")
    )
    _plot_real_vs_recon_by_sample(
        test_samples_for_grid, "test", os.path.join(out_dir, "real_vs_recon_by_sample_test.png")
    )

    # Scatter: real (x) vs reconstructed (y) per band
    _plot_real_vs_recon_scatter(
        train_real_bp, train_recon_bp, BAND_NAMES,
        os.path.join(out_dir, "real_vs_recon_scatter_train.png"), title_prefix="Train")
    _plot_real_vs_recon_scatter(
        test_real_bp, test_recon_bp, BAND_NAMES,
        os.path.join(out_dir, "real_vs_recon_scatter_test.png"), title_prefix="Test")
    _plot_real_vs_recon_scatter_combined(
        train_real_bp, train_recon_bp, test_real_bp, test_recon_bp, BAND_NAMES,
        os.path.join(out_dir, "real_vs_recon_scatter_train_vs_test.png"))
    _plot_real_vs_recon_scatter_test_relative(
        test_real_bp,
        test_recon_bp,
        BAND_NAMES,
        os.path.join(out_dir, "real_vs_reconstructed_scatter_test_relative.png"),
    )

    print(f"Saved stats JSON: {summary_json_path}")
    print(f"Saved summary figure: {summary_figure_path}")
    print(f"Saved real vs recon by subject: train & test")
    print(f"Saved real vs recon by sample: train & test")
    print(f"Saved real vs recon scatter: train, test, train vs test")
    print(f"Saved real vs recon scatter (test relative alpha/gamma)")


if __name__ == "__main__":
    main()
