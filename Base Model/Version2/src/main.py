import argparse
import json
import os
import random
from itertools import chain
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim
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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def try_load_checkpoint(model, path, device):
    if not os.path.isfile(path):
        return False
    try:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state, strict=True)
        return True
    except Exception as e:
        print(f"Checkpoint not loaded (model structure may have changed): {e}")
        return False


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


def _build_model(cfg: Dict, project_root: str) -> EEGfMRITransformerModel:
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
    """Keep the first chunk half visible and mask the second half for all splits."""
    batch_size, num_channels, _ = eeg.shape
    num_chunks = int(model.eeg_encoder.num_chunks)
    return build_fixed_mask(
        batch_size=batch_size,
        num_channels=num_channels,
        num_chunks=num_chunks,
        visible_fraction=float(masking_cfg["visible_fraction"]),
        device=eeg.device,
    )


def _resolve_run_name(cfg: Dict, cli_run_name: Optional[str]) -> str:
    run_name = cli_run_name or cfg.get("run_name")
    if run_name is None or not str(run_name).strip():
        raise RuntimeError(
            "A run name is required. Set config.yaml 'run_name' or pass '--run-name <name>'."
        )
    return str(run_name).strip()


def _validate_batch_sampling_rate(actual_hz: float, expected_hz: float) -> None:
    if not np.isclose(actual_hz, expected_hz, atol=1e-6):
        raise RuntimeError(
            f"Expected EEG sampling rate {expected_hz:.6f} Hz, but batch uses {actual_hz:.6f} Hz. "
            "Rebuild processed_datasets with the fixed sampling-rate preprocessing step."
        )


def _describe_pretrained_tuning(mode: str, tunable_blocks: int, train_norm: bool) -> str:
    mode = str(mode)
    if mode == "full":
        return "all pretrained parameters"
    if mode == "norm_only":
        return "final norm only" if train_norm else "no pretrained parameters"
    if mode == "tail_blocks":
        parts = []
        if tunable_blocks > 0:
            parts.append(f"last {tunable_blocks} block(s)")
        if train_norm:
            parts.append("final norm")
        return " + ".join(parts) if parts else "no pretrained parameters"
    raise ValueError(f"Unsupported pretrained tuning mode: {mode}")


def _set_pretrained_trainability(model: EEGfMRITransformerModel, cfg: Dict, epoch: int):
    """Freeze/unfreeze pretrained parts based on epoch."""
    fmri_cfg = cfg["fmri"]
    eeg_cfg = cfg["eeg"]

    fmri_freeze_epochs = int(fmri_cfg.get("pretrained_freeze_epochs", 0))
    eeg_freeze_epochs = int(eeg_cfg.get("pretrained_freeze_epochs", 0))
    fmri_tuning_mode = str(fmri_cfg.get("pretrained_tuning_mode", "full"))
    eeg_tuning_mode = str(eeg_cfg.get("pretrained_tuning_mode", "full"))
    fmri_tunable_blocks = int(fmri_cfg.get("pretrained_tunable_blocks", 0))
    eeg_tunable_blocks = int(eeg_cfg.get("pretrained_tunable_blocks", 0))
    fmri_train_norm = bool(fmri_cfg.get("pretrained_train_norm", True))
    eeg_train_norm = bool(eeg_cfg.get("pretrained_train_norm", True))

    if getattr(model, "is_fmri_pretrained", False):
        trainable = epoch >= fmri_freeze_epochs
        model.set_fmri_trainable(
            trainable,
            mode=fmri_tuning_mode,
            tunable_blocks=fmri_tunable_blocks,
            train_norm=fmri_train_norm,
        )
        model._fmri_force_eval_when_training = not trainable
        if epoch == 0 and fmri_freeze_epochs > 0:
            print(f"[pretrain] fMRI encoder frozen for first {fmri_freeze_epochs} epochs")
        if fmri_freeze_epochs > 0 and epoch == fmri_freeze_epochs:
            print(
                "[pretrain] fMRI encoder tuning enabled for "
                f"{_describe_pretrained_tuning(fmri_tuning_mode, fmri_tunable_blocks, fmri_train_norm)}"
            )

    if getattr(model, "eeg_pretrained_initialized", False):
        trainable = epoch >= eeg_freeze_epochs
        model.set_eeg_transformer_trainable(
            trainable,
            mode=eeg_tuning_mode,
            tunable_blocks=eeg_tunable_blocks,
            train_norm=eeg_train_norm,
        )
        model._eeg_blocks_force_eval_when_training = not trainable
        if epoch == 0 and eeg_freeze_epochs > 0:
            print(f"[pretrain] EEG Transformer blocks frozen for first {eeg_freeze_epochs} epochs")
        if eeg_freeze_epochs > 0 and epoch == eeg_freeze_epochs:
            print(
                "[pretrain] EEG Transformer tuning enabled for "
                f"{_describe_pretrained_tuning(eeg_tuning_mode, eeg_tunable_blocks, eeg_train_norm)}"
            )


def _build_optimizer(model: EEGfMRITransformerModel, cfg: Dict):
    optimizer_cfg = cfg.get("optimizer", {})
    base_lr = float(cfg["learning_rate"])
    weight_decay = float(optimizer_cfg.get("weight_decay", 1e-4))
    fmri_lr_scale = float(optimizer_cfg.get("pretrained_fmri_lr_scale", 1.0))
    eeg_lr_scale = float(optimizer_cfg.get("pretrained_eeg_lr_scale", 1.0))

    fmri_params = list(model.fmri_encoder.parameters()) if hasattr(model, "fmri_encoder") else []
    eeg_pretrained_params = []
    if hasattr(model, "eeg_encoder"):
        eeg_pretrained_params = list(
            chain(model.eeg_encoder.blocks.parameters(), model.eeg_encoder.norm.parameters())
        )

    reserved_param_ids = {id(p) for p in chain(fmri_params, eeg_pretrained_params)}
    base_params = [p for p in model.parameters() if id(p) not in reserved_param_ids]

    param_groups = []
    if base_params:
        param_groups.append({"name": "base", "params": base_params, "lr": base_lr})
    if fmri_params:
        param_groups.append(
            {"name": "fmri_pretrained", "params": fmri_params, "lr": base_lr * fmri_lr_scale}
        )
    if eeg_pretrained_params:
        param_groups.append(
            {"name": "eeg_pretrained", "params": eeg_pretrained_params, "lr": base_lr * eeg_lr_scale}
        )

    optimizer = optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)
    return optimizer


def _run_epoch(
    *,
    model: torch.nn.Module,
    loader_iter,
    device: torch.device,
    optimizer,
    sample_rate_hz: float,
    bandpower_loss_weight: float,
    time_mse_loss_weight: float,
    max_grad_norm: float,
    train_mode: bool,
    desc: str,
    masking_cfg: Dict,
):
    if train_mode:
        model.train()
        # If pretrained components are frozen, keep them in eval mode so dropout does not inject noise
        # during the warm-up freeze phase.
        if getattr(model, "_fmri_force_eval_when_training", False) and hasattr(model, "fmri_encoder"):
            model.fmri_encoder.eval()
        if getattr(model, "_eeg_blocks_force_eval_when_training", False) and hasattr(model, "eeg_encoder"):
            model.eeg_encoder.blocks.eval()
            model.eeg_encoder.norm.eval()
    else:
        model.eval()

    band_losses: List[float] = []
    total_losses: List[float] = []
    per_band_abs = [[] for _ in BAND_NAMES]

    pbar = tqdm(loader_iter, desc=desc, dynamic_ncols=True, leave=False)

    for batch in pbar:
        fmri = batch["fmri"].to(device)
        eeg = batch["eeg"].to(device)
        eeg_fs = batch.get("eeg_fs")

        with torch.set_grad_enabled(train_mode):
            eeg_mask = _build_half_visible_eeg_mask(model, eeg, masking_cfg)
            recon, masks = model(
                fmri,
                eeg,
                create_masks=True,
                eeg_masks=eeg_mask,
            )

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
            band_loss = stats["loss"]

            if time_mse_loss_weight > 0:
                time_total, _, _ = model.compute_reconstruction_loss(
                    recon,
                    eeg,
                    masks,
                    loss_region=str(masking_cfg["loss_region"]),
                )
            else:
                time_total = None

            loss = bandpower_loss_weight * band_loss
            if time_total is not None:
                loss = loss + time_mse_loss_weight * time_total

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        band_losses.append(float(band_loss.item()))
        total_losses.append(float(loss.item()))
        abs_err = stats["abs_err"].detach().cpu().numpy()  # (B,4)
        for i in range(len(BAND_NAMES)):
            per_band_abs[i].extend(abs_err[:, i].tolist())

        post = {"loss": f"{band_loss.item():.6f}", "total": f"{loss.item():.6f}"}
        if time_total is not None:
            post["time_mse_masked"] = f"{time_total.item():.6f}"
        for i, name in enumerate(BAND_NAMES):
            if per_band_abs[i]:
                post[name] = f"{np.mean(per_band_abs[i]):.4f}"
        pbar.set_postfix(post)

    band_means = {
        BAND_NAMES[i]: float(np.mean(per_band_abs[i])) if per_band_abs[i] else float("nan")
        for i in range(len(BAND_NAMES))
    }
    return {
        "loss": float(np.mean(band_losses)) if band_losses else float("nan"),
        "total_loss": float(np.mean(total_losses)) if total_losses else float("nan"),
        "band_mae": band_means,
    }


def _save_band_snapshot(out_dir: str, recon_bp: torch.Tensor, real_bp: torch.Tensor):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "reconstructed_bandpower.npy"), recon_bp.detach().cpu().numpy())
    np.save(os.path.join(out_dir, "real_bandpower.npy"), real_bp.detach().cpu().numpy())


def _plot_training_curves(history: Dict, out_path: str):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("[warn] matplotlib not installed; skipping training curve plot.")
        return
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train", linewidth=1.4)
    axes[0].plot(epochs, history["eval_loss"], label="Eval", linewidth=1.4)
    axes[0].set_title("Band-Power Loss (Masked Second Half)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE on masked-half 4-band vectors")
    axes[0].legend()

    for band in BAND_NAMES:
        axes[1].plot(epochs, history[f"eval_{band}_mae"], label=band)
    axes[1].set_title("Eval Per-Band MAE (Masked Second Half)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Absolute Error on masked half")
    axes[1].legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Train EEG-from-fMRI reconstruction with a fixed half-visible / half-masked EEG target."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override. If omitted, config.yaml 'batch_size' is used.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name override. If omitted, config.yaml 'run_name' is used.",
    )
    args = parser.parse_args()

    feature_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parent_root = os.path.dirname(feature_root)

    local_config = os.path.join(feature_root, "config.yaml")
    parent_config = os.path.join(parent_root, "config.yaml")

    if os.path.isfile(local_config):
        config_path = local_config
    else:
        config_path = parent_config

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)

    run_name = _resolve_run_name(cfg, args.run_name)
    masking_cfg = resolve_masking_config(cfg)
    mask_meta = masking_metadata(
        signal_length=int(cfg["eeg"]["signal_length"]),
        chunk_size=int(cfg["eeg"]["chunk_size"]),
        visible_fraction=float(masking_cfg["visible_fraction"]),
    )

    print(f"Using config: {config_path}")
    print(f"Run name: {run_name}")
    set_seed(int(cfg.get("seed", 42)))

    if cfg.get("device", "auto") == "auto":
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(cfg["device"])

    print(f"Using device: {device}")
    batch_size = int(cfg["batch_size"])
    print(f"Using batch size: {batch_size}")
    print(
        "[masking] "
        f"visible_chunks={mask_meta['visible_chunks']} "
        f"masked_chunks={mask_meta['masked_chunks']} "
        f"visible_samples={mask_meta['visible_samples']} "
        f"masked_samples={mask_meta['masked_samples']}"
    )

    epochs = int(cfg["epochs_number"])
    lr = float(cfg["learning_rate"])
    output_save_every = int(cfg.get("output_save_every", 100))
    resume_from_best = bool(cfg.get("resume_from_best_checkpoint", True))

    subject_ids = list(cfg["subject_id"])
    eval_subject_id = cfg["eval_subject_id"]

    sample_rate_hz = float(
        cfg.get("bandpower_sampling_rate_hz", cfg.get("eeg", {}).get("fixed_sampling_rate_hz", 500.0))
    )
    bandpower_loss_weight = float(cfg.get("bandpower_loss_weight", 1.0))
    time_mse_loss_weight = float(cfg.get("time_mse_loss_weight", 0.1))
    optimizer_cfg = cfg.get("optimizer", {})
    max_grad_norm = float(optimizer_cfg.get("max_grad_norm", 1.0))
    early_stop_cfg = cfg.get("early_stopping", {})
    early_stop_enabled = bool(early_stop_cfg.get("enabled", False))
    early_stop_patience = max(1, int(early_stop_cfg.get("patience", 20)))
    early_stop_min_delta = float(early_stop_cfg.get("min_delta", 0.0))

    save_dir = _resolve_runtime_path(feature_root, cfg["save_dir"])

    model = _build_model(cfg, project_root=feature_root).to(device)

    run_results_dir = os.path.join(feature_root, "Results", "runs", run_name)
    train_results_dir = os.path.join(run_results_dir, "train")
    eval_results_dir = os.path.join(run_results_dir, "eval")
    os.makedirs(train_results_dir, exist_ok=True)
    os.makedirs(eval_results_dir, exist_ok=True)

    best_model_path = os.path.join(train_results_dir, "best_model.pth")
    final_model_path = os.path.join(train_results_dir, "final_model.pth")
    history_path = os.path.join(train_results_dir, "training_history.json")
    history_fig = os.path.join(train_results_dir, "training_history.png")
    config_snapshot_path = os.path.join(run_results_dir, "resolved_config.json")

    resolved_cfg = dict(cfg)
    resolved_cfg["run_name"] = run_name
    with open(config_snapshot_path, "w") as f:
        json.dump(resolved_cfg, f, indent=2)

    if resume_from_best and try_load_checkpoint(model, best_model_path, device):
        print("Resuming from previous best checkpoint.")
    else:
        if not resume_from_best and os.path.isfile(best_model_path):
            print("Checkpoint resume disabled by config; starting from initial model weights.")
        else:
            print("Starting from initial model weights.")

    params = {"batch_size": batch_size}
    train_loaders = [load_datasets(sub, save_dir, params, shuffle=True) for sub in subject_ids]
    eval_loader = load_datasets(eval_subject_id, save_dir, params, shuffle=False)

    optimizer = _build_optimizer(model, cfg)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for group in optimizer.param_groups:
        print(
            f"[optim] group={group.get('name', 'unnamed')} "
            f"lr={group['lr']:.2e} tensors={len(group['params'])}"
        )
    if early_stop_enabled:
        print(
            f"[early_stop] patience={early_stop_patience} "
            f"min_delta={early_stop_min_delta:.6f}"
        )

    history = {
        "run_name": run_name,
        "band_names": BAND_NAMES,
        "sample_rate_hz": sample_rate_hz,
        "resume_from_best_checkpoint": resume_from_best,
        "results_dir": run_results_dir,
        "train_subjects": subject_ids,
        "eval_subject_id": eval_subject_id,
        "masking": {
            **masking_cfg,
            **mask_meta,
        },
        "optimizer": {
            "learning_rate": lr,
            "weight_decay": float(optimizer_cfg.get("weight_decay", 1e-4)),
            "max_grad_norm": max_grad_norm,
            "pretrained_fmri_lr_scale": float(optimizer_cfg.get("pretrained_fmri_lr_scale", 1.0)),
            "pretrained_eeg_lr_scale": float(optimizer_cfg.get("pretrained_eeg_lr_scale", 1.0)),
        },
        "early_stopping": {
            "enabled": early_stop_enabled,
            "patience": early_stop_patience,
            "min_delta": early_stop_min_delta,
        },
        "train_loss": [],
        "eval_loss": [],
        "train_total_loss": [],
        "eval_total_loss": [],
        "best_eval_loss": None,
        "best_epoch": None,
        "stopped_early": False,
        "stopped_epoch": None,
    }
    for band in BAND_NAMES:
        history[f"train_{band}_mae"] = []
        history[f"eval_{band}_mae"] = []

    best_eval_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(epochs):
        _set_pretrained_trainability(model, cfg, epoch)

        train_iter = chain.from_iterable(train_loaders)
        train_stats = _run_epoch(
            model=model,
            loader_iter=train_iter,
            device=device,
            optimizer=optimizer,
            sample_rate_hz=sample_rate_hz,
            bandpower_loss_weight=bandpower_loss_weight,
            time_mse_loss_weight=time_mse_loss_weight,
            max_grad_norm=max_grad_norm,
            train_mode=True,
            desc=f"Training epoch {epoch+1}",
            masking_cfg=masking_cfg,
        )

        eval_stats = _run_epoch(
            model=model,
            loader_iter=eval_loader,
            device=device,
            optimizer=None,
            sample_rate_hz=sample_rate_hz,
            bandpower_loss_weight=bandpower_loss_weight,
            time_mse_loss_weight=time_mse_loss_weight,
            max_grad_norm=max_grad_norm,
            train_mode=False,
            desc=f"Evaluating epoch {epoch+1}",
            masking_cfg=masking_cfg,
        )

        scheduler.step()

        history["train_loss"].append(train_stats["loss"])
        history["eval_loss"].append(eval_stats["loss"])
        history["train_total_loss"].append(train_stats["total_loss"])
        history["eval_total_loss"].append(eval_stats["total_loss"])
        for band in BAND_NAMES:
            history[f"train_{band}_mae"].append(train_stats["band_mae"][band])
            history[f"eval_{band}_mae"].append(eval_stats["band_mae"][band])

        improved = eval_stats["loss"] < (best_eval_loss - early_stop_min_delta)
        if improved:
            best_eval_loss = eval_stats["loss"]
            history["best_eval_loss"] = best_eval_loss
            history["best_epoch"] = epoch + 1
            torch.save(model.state_dict(), best_model_path)
            best_txt = " [best saved]"
            epochs_without_improvement = 0
        else:
            best_txt = ""
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch+1}/{epochs}: "
            f"Train Loss={train_stats['loss']:.6f} (total {train_stats['total_loss']:.6f}), "
            f"Eval Loss={eval_stats['loss']:.6f} (total {eval_stats['total_loss']:.6f}){best_txt}"
        )

        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)
        _plot_training_curves(history, history_fig)

        if (epoch + 1) % output_save_every == 0:
            model.eval()
            with torch.no_grad():
                batch = next(iter(eval_loader))
                fmri = batch["fmri"].to(device)
                eeg = batch["eeg"].to(device)
                eeg_mask = _build_half_visible_eeg_mask(model, eeg, masking_cfg)
                recon, _ = model(fmri, eeg, create_masks=True, eeg_masks=eeg_mask)
                snap = band_errors(
                    recon,
                    eeg,
                    sample_rate_hz,
                    chunk_mask=eeg_mask,
                    chunk_size=int(model.decoder.chunk_size),
                    loss_region=str(masking_cfg["loss_region"]),
                )
                out_dir = os.path.join(eval_results_dir, "bandpower_snapshots", f"epoch_{epoch+1}")
                _save_band_snapshot(out_dir, snap["recon_bp"], snap["real_bp"])

        if early_stop_enabled and epochs_without_improvement >= early_stop_patience:
            history["stopped_early"] = True
            history["stopped_epoch"] = epoch + 1
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)
            _plot_training_curves(history, history_fig)
            print(
                f"[early_stop] No eval improvement greater than {early_stop_min_delta:.6f} "
                f"for {early_stop_patience} epochs. Stopping at epoch {epoch+1}."
            )
            break

    torch.save(model.state_dict(), final_model_path)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    _plot_training_curves(history, history_fig)

    print(
        f"Training complete for run '{run_name}'. Best model: {best_model_path}; "
        f"final model: {final_model_path}; history: {history_path}"
    )


if __name__ == "__main__":
    main()
