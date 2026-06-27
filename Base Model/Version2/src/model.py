from itertools import chain

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .decoder import EEGfMRIDecoder
from .eeg_encoder import EEGEncoder
from .fmri_encoder import fmri_Encoder
from .fmri_fm_mae_encoder import FMRIFMMaeEncoder
from .pretrained_labram import init_eeg_encoder_from_labram


class EEGfMRITransformerModel(nn.Module):
    """EEG-from-fMRI reconstruction model with optional pretrained initializers.

    - EEG path: your local `EEGEncoder`, optionally *partially initialized* from LaBraM blocks.
    - fMRI path:
        - default: your local `fmri_Encoder` (4D patching)
        - pretrained: `FMRIFMMaeEncoder` (fmri-fm MAE) with a deterministic volume->pseudo-video adapter

    When pretrained fMRI is enabled, the fMRI encoder output dim is 768. This model will project
    fMRI features down to `decoder_embed_dim`.

    When LaBraM init is enabled, the EEG encoder embed dim should be 200 with 12 blocks and 10 heads
    to match the checkpoint weights.
    """

    def __init__(
        self,
        *,
        # --- fMRI encoder (default path) ---
        fmri_img_size: Tuple[int, int, int, int] = (96, 96, 96, 10),
        fmri_patch_size: Tuple[int, int, int, int] = (16, 16, 16, 1),
        fmri_in_channels: int = 1,
        fmri_embed_dim: int = 24,
        fmri_aggregate_patches: bool = True,
        fmri_aggregation_method: str = "attention",
        fmri_num_heads: int = 8,
        fmri_num_layers: int = 6,
        fmri_dropout: float = 0.1,
        fmri_use_patch_tokens: bool = True,
        # --- fMRI pretrained encoder (fmri-fm MAE) ---
        fmri_pretrained_checkpoint_dir: Optional[str] = None,
        fmri_pretrained_target_hw: Tuple[int, int] = (128, 256),
        fmri_pretrained_num_frames: int = 16,
        fmri_pretrained_t_patch_size: int = 2,
        fmri_pretrained_patch_size: int = 16,
        fmri_pretrained_voxel_selection: str = "linspace",
        fmri_pretrained_freeze: bool = True,
        # --- EEG encoder ---
        eeg_signal_length: int = 2000,
        eeg_chunk_size: int = 100,
        eeg_num_channels: int = 30,
        eeg_embed_dim: int = 24,
        eeg_depth: int = 6,
        eeg_num_heads: int = 8,
        eeg_mlp_ratio: float = 4.0,
        eeg_drop_rate: float = 0.1,
        eeg_attn_drop_rate: float = 0.1,
        eeg_drop_path_rate: float = 0.1,
        eeg_mask_ratio: float = 0.15,
        # --- EEG pretrained init (LaBraM) ---
        eeg_pretrained_labram_dir: Optional[str] = None,
        eeg_pretrained_strict_shapes: bool = True,
        # --- Decoder ---
        decoder_embed_dim: int = 24,
        decoder_num_heads: int = 8,
        decoder_num_layers: int = 6,
        decoder_mlp_ratio: float = 4.0,
        decoder_drop_rate: float = 0.1,
        decoder_attn_drop_rate: float = 0.1,
        decoder_drop_path_rate: float = 0.1,
        decoder_masked_weight: float = 0.85,
        # --- Reconstruction ---
        reconstruction_chunk_size: int = 100,
        reconstruction_num_channels: int = 30,
    ):
        super().__init__()

        self.is_fmri_pretrained = fmri_pretrained_checkpoint_dir is not None
        self.fmri_use_patch_tokens = bool(fmri_use_patch_tokens)

        # fMRI encoder
        if self.is_fmri_pretrained:
            self.fmri_encoder = FMRIFMMaeEncoder(
                checkpoint_dir=fmri_pretrained_checkpoint_dir,
                target_hw=fmri_pretrained_target_hw,
                num_frames=fmri_pretrained_num_frames,
                t_patch_size=fmri_pretrained_t_patch_size,
                patch_size=fmri_pretrained_patch_size,
                voxel_selection=fmri_pretrained_voxel_selection,
                freeze=fmri_pretrained_freeze,
            )
            fmri_out_dim = self.fmri_encoder.pretrained_cfg.embed_dim
            # pretrained path returns pooled CLS vector; ignore patch-token conditioning
            self.fmri_use_patch_tokens = False
        else:
            self.fmri_encoder = fmri_Encoder(
                img_size=fmri_img_size,
                embed_dim=fmri_embed_dim,
                patch_size=fmri_patch_size,
                in_channels=fmri_in_channels,
                aggregate_patches=fmri_aggregate_patches,
                aggregation_method=fmri_aggregation_method,
                num_heads=fmri_num_heads,
                num_layers=fmri_num_layers,
                dropout=fmri_dropout,
            )
            fmri_out_dim = int(fmri_embed_dim)

        # EEG encoder
        self.eeg_encoder = EEGEncoder(
            signal_length=eeg_signal_length,
            chunk_size=eeg_chunk_size,
            num_channels=eeg_num_channels,
            embed_dim=eeg_embed_dim,
            depth=eeg_depth,
            num_heads=eeg_num_heads,
            mlp_ratio=eeg_mlp_ratio,
            drop_rate=eeg_drop_rate,
            attn_drop_rate=eeg_attn_drop_rate,
            drop_path_rate=eeg_drop_path_rate,
            mask_ratio=eeg_mask_ratio,
        )

        self.eeg_pretrained_initialized = False
        if eeg_pretrained_labram_dir:
            n_copied, n_skipped = init_eeg_encoder_from_labram(
                self.eeg_encoder,
                eeg_pretrained_labram_dir,
                strict_shapes=bool(eeg_pretrained_strict_shapes),
            )
            self.eeg_pretrained_initialized = True
            print(
                f"[pretrain] LaBraM init applied: copied={n_copied} skipped={n_skipped} from {eeg_pretrained_labram_dir}"
            )

        # Decoder (works in its own embedding space)
        self.decoder = EEGfMRIDecoder(
            embed_dim=decoder_embed_dim,
            num_heads=decoder_num_heads,
            num_layers=decoder_num_layers,
            mlp_ratio=decoder_mlp_ratio,
            drop_rate=decoder_drop_rate,
            attn_drop_rate=decoder_attn_drop_rate,
            drop_path_rate=decoder_drop_path_rate,
            chunk_size=reconstruction_chunk_size,
            num_channels=reconstruction_num_channels,
            masked_weight=decoder_masked_weight,
        )

        # Projection adapters if dims differ
        self.eeg_to_decoder = (
            nn.Identity() if int(eeg_embed_dim) == int(decoder_embed_dim) else nn.Linear(int(eeg_embed_dim), int(decoder_embed_dim))
        )
        self.fmri_to_decoder = (
            nn.Identity() if int(fmri_out_dim) == int(decoder_embed_dim) else nn.Linear(int(fmri_out_dim), int(decoder_embed_dim))
        )

    def forward(
        self,
        fmri_data: torch.Tensor,
        eeg_data: torch.Tensor,
        create_masks: bool = True,
        eeg_masks: Optional[torch.Tensor] = None,
        save_decoder_features: bool = False,
        decoder_save_dir: Optional[str] = None,
        epoch: Optional[int] = None,
        decoder_save_every: int = 100,
    ):
        """Forward pass.

        Returns:
            reconstructed_eeg: (B, C, signal_length)
            masks_expanded: (B, C, num_chunks)
        """
        if self.is_fmri_pretrained:
            fmri_features = self.fmri_encoder(fmri_data)  # (B, 768)
        else:
            fmri_agg, fmri_tokens = self.fmri_encoder(fmri_data, return_tokens=True)
            fmri_features = fmri_tokens if self.fmri_use_patch_tokens else fmri_agg
            if fmri_features is None:
                raise RuntimeError(
                    "fMRI conditioning features are None. If fmri_use_patch_tokens=False, "
                    "ensure fmri_aggregate_patches=True."
                )

        eeg_features, masks_expanded = self.eeg_encoder(
            eeg_data,
            create_masks=create_masks,
            masks=eeg_masks,
        )  # (B, C, num_chunks, eeg_dim)

        # Project into decoder space
        eeg_features = self.eeg_to_decoder(eeg_features)

        if fmri_features.dim() == 2:
            fmri_features = self.fmri_to_decoder(fmri_features)
        elif fmri_features.dim() == 3:
            fmri_features = self.fmri_to_decoder(fmri_features)
        else:
            raise ValueError(f"Unexpected fmri_features shape: {tuple(fmri_features.shape)}")

        reconstructed_eeg = self.decoder(
            eeg_features,
            fmri_features,
            masks_expanded,
            save_flag=save_decoder_features,
            epoch=epoch,
            save_dir=decoder_save_dir,
            save_every=decoder_save_every,
        )

        return reconstructed_eeg, masks_expanded

    def compute_reconstruction_loss(self, reconstructed_eeg, original_eeg, masks, loss_region="weighted"):
        return self.decoder.compute_reconstruction_loss(
            reconstructed_eeg,
            original_eeg,
            masks,
            loss_region=loss_region,
        )

    def get_fmri_features(self, fmri_data):
        if self.is_fmri_pretrained:
            return self.fmri_encoder(fmri_data)
        return self.fmri_encoder(fmri_data)

    def get_eeg_features(self, eeg_data, create_masks: bool = True):
        return self.eeg_encoder(eeg_data, create_masks=create_masks)

    @staticmethod
    def _set_transformer_component_trainability(
        blocks: nn.ModuleList,
        norm: nn.Module,
        *,
        trainable: bool,
        mode: str,
        tunable_blocks: int,
        train_norm: bool,
    ):
        for p in chain(blocks.parameters(), norm.parameters()):
            p.requires_grad = False

        if not trainable:
            return

        mode = str(mode)
        if mode == "full":
            for p in chain(blocks.parameters(), norm.parameters()):
                p.requires_grad = True
            return

        if train_norm:
            for p in norm.parameters():
                p.requires_grad = True

        if mode == "norm_only":
            return

        if mode == "tail_blocks":
            if tunable_blocks <= 0:
                return
            for blk in list(blocks)[-int(tunable_blocks) :]:
                for p in blk.parameters():
                    p.requires_grad = True
            return

        raise ValueError(f"Unsupported pretrained tuning mode: {mode}")

    def set_fmri_trainable(
        self,
        trainable: bool,
        *,
        mode: str = "full",
        tunable_blocks: int = 0,
        train_norm: bool = True,
    ):
        if not self.is_fmri_pretrained or not hasattr(self.fmri_encoder, "encoder"):
            for p in self.fmri_encoder.parameters():
                p.requires_grad = bool(trainable)
            return

        for p in self.fmri_encoder.parameters():
            p.requires_grad = False

        self._set_transformer_component_trainability(
            self.fmri_encoder.encoder.blocks,
            self.fmri_encoder.encoder.norm,
            trainable=trainable,
            mode=mode,
            tunable_blocks=tunable_blocks,
            train_norm=train_norm,
        )

    def set_eeg_transformer_trainable(
        self,
        trainable: bool,
        *,
        mode: str = "full",
        tunable_blocks: int = 0,
        train_norm: bool = True,
    ):
        # Keep chunk/channel/position embeddings trainable; only gate pretrained Transformer blocks + final norm.
        self._set_transformer_component_trainability(
            self.eeg_encoder.blocks,
            self.eeg_encoder.norm,
            trainable=trainable,
            mode=mode,
            tunable_blocks=tunable_blocks,
            train_norm=train_norm,
        )
