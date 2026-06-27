import json
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FMRIFMConfig:
    img_size: Tuple[int, int]
    patch_size: int
    in_chans: int
    num_frames: int
    t_patch_size: int
    depth: int
    embed_dim: int
    num_heads: int


class _SepPosEmbed(nn.Module):
    def __init__(self, weight_spatial: torch.Tensor, weight_temporal: torch.Tensor):
        super().__init__()
        self.weight_spatial = nn.Parameter(weight_spatial)
        self.weight_temporal = nn.Parameter(weight_temporal)

    @staticmethod
    def _infer_hw_from_n(n: int, hint_hw: Tuple[int, int]) -> Tuple[int, int]:
        h, w = hint_hw
        if h * w == n:
            return h, w
        # fallback: factorize to nearest
        for hh in range(int(n**0.5), 0, -1):
            if n % hh == 0:
                return hh, n // hh
        return n, 1

    def spatial(self, grid_hw: Tuple[int, int]) -> torch.Tensor:
        """Return spatial pos embeddings for a given patch grid (H_patches, W_patches)."""
        # stored as (1, N0, D)
        w = self.weight_spatial
        b, n0, d = w.shape
        h0, w0 = self._infer_hw_from_n(n0, hint_hw=(14, 35))
        if (h0, w0) == grid_hw:
            return w

        # interpolate in 2D
        w2 = w.reshape(1, h0, w0, d).permute(0, 3, 1, 2)  # (1, D, H0, W0)
        w2i = F.interpolate(w2, size=grid_hw, mode="bicubic", align_corners=False)
        out = w2i.permute(0, 2, 3, 1).reshape(1, grid_hw[0] * grid_hw[1], d)
        return out

    def temporal(self, n_tubelets: int) -> torch.Tensor:
        """Return temporal embeddings for a given number of tubelets."""
        w = self.weight_temporal  # (T0, 1, D)
        t0, one, d = w.shape
        if t0 == n_tubelets:
            return w

        # interpolate along time
        wt = w.permute(1, 2, 0)  # (1, D, T0)
        wti = F.interpolate(wt, size=n_tubelets, mode="linear", align_corners=False)
        out = wti.permute(2, 0, 1)  # (T,1,D)
        return out


class _SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        if self.head_dim * self.num_heads != dim:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # (B,H,N,hd)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        # scaled dot-product attention
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        return self.proj(out)


class _MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _SelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MLP(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class FMRIFMMaeEncoder(nn.Module):
    """Offline fMRI-fm MAE encoder wrapper.

    Notes:
      - The checkpoint expects *video-like* inputs (H,W,T). Your pipeline has volumetric fMRI (H,W,D,T).
      - This encoder uses a deterministic voxel-selection adapter to reshape the volume into a pseudo-video.
      - This makes the model runnable and leverages pretrained weights, but is not a principled cortical mapping.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        target_hw: Tuple[int, int] = (128, 256),
        num_frames: int = 16,
        t_patch_size: int = 2,
        patch_size: int = 16,
        voxel_selection: str = "linspace",
        freeze: bool = True,
    ):
        super().__init__()

        self.checkpoint_dir = checkpoint_dir
        self.target_hw = tuple(int(x) for x in target_hw)
        self.num_frames = int(num_frames)
        self.t_patch_size = int(t_patch_size)
        self.patch_size = int(patch_size)
        self.voxel_selection = str(voxel_selection)

        cfg_path = os.path.join(checkpoint_dir, "config.json")
        with open(cfg_path, "r") as f:
            raw_cfg = json.load(f)

        self.pretrained_cfg = FMRIFMConfig(
            img_size=tuple(raw_cfg["img_size"]),
            patch_size=int(raw_cfg["patch_size"]),
            in_chans=int(raw_cfg["in_chans"]),
            num_frames=int(raw_cfg["num_frames"]),
            t_patch_size=int(raw_cfg["t_patch_size"]),
            depth=int(raw_cfg["depth"]),
            embed_dim=int(raw_cfg["embed_dim"]),
            num_heads=int(raw_cfg["num_heads"]),
        )

        # Encoder components (named to match checkpoint keys under the "encoder." prefix)
        self.encoder = nn.Module()
        self.encoder.patch_embed = nn.Linear(self.t_patch_size * self.patch_size * self.patch_size, self.pretrained_cfg.embed_dim)

        # Pos embeddings
        # We'll load pretrained tensors into these params; shapes in checkpoint:
        #   encoder.pos_embed.weight_spatial: (1, 490, D)
        #   encoder.pos_embed.weight_temporal: (8, 1, D)
        self.encoder.pos_embed = _SepPosEmbed(
            weight_spatial=torch.zeros(1, 490, self.pretrained_cfg.embed_dim),
            weight_temporal=torch.zeros(8, 1, self.pretrained_cfg.embed_dim),
        )
        self.encoder.cls_token = nn.Parameter(torch.zeros(1, 1, self.pretrained_cfg.embed_dim))
        self.encoder.cls_token_pos = nn.Parameter(torch.zeros(1, 1, self.pretrained_cfg.embed_dim))

        self.encoder.blocks = nn.ModuleList(
            [_Block(self.pretrained_cfg.embed_dim, self.pretrained_cfg.num_heads, mlp_ratio=4.0) for _ in range(self.pretrained_cfg.depth)]
        )
        self.encoder.norm = nn.LayerNorm(self.pretrained_cfg.embed_dim)

        self._load_encoder_weights()

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

        # deterministic voxel indices will be created on first forward when volume size is known
        self.register_buffer("_voxel_idx", torch.empty(0, dtype=torch.long), persistent=False)
        self._cached_voxel_v = None

    def _load_encoder_weights(self):
        st_path = os.path.join(self.checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(self.checkpoint_dir, "pytorch_model.bin")
        if os.path.isfile(st_path):
            try:
                from safetensors.torch import load_file
                full = load_file(st_path, device="cpu")
            except ModuleNotFoundError:
                raise ModuleNotFoundError(
                    "Loading model.safetensors requires the 'safetensors' package. "
                    "Install it with: pip install safetensors"
                ) from None
        elif os.path.isfile(pt_path):
            try:
                full = torch.load(pt_path, map_location="cpu", weights_only=True)
            except TypeError:
                full = torch.load(pt_path, map_location="cpu")
            if not isinstance(full, dict):
                full = getattr(full, "state_dict", lambda: full)()
            # HuggingFace often saves as {"model": state_dict} or similar
            if "model" in full and isinstance(full["model"], dict):
                full = full["model"]
            elif "state_dict" in full and isinstance(full["state_dict"], dict):
                full = full["state_dict"]
        else:
            raise FileNotFoundError(
                f"Missing checkpoint in {self.checkpoint_dir}. "
                "Expected model.safetensors or pytorch_model.bin"
            )
        enc = {k[len("encoder.") :]: v for k, v in full.items() if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(enc, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys while loading encoder weights: {unexpected[:10]}")
        if missing:
            # Allow missing if we changed interpolation target sizes; but core weights should load.
            core_missing = [k for k in missing if not (k.startswith("pos_embed.") or k in ("cls_token", "cls_token_pos"))]
            if core_missing:
                raise RuntimeError(f"Missing core encoder keys: {core_missing[:10]}")

    def _build_voxel_idx(self, v: int, hw: Tuple[int, int], device: torch.device) -> torch.Tensor:
        n = int(hw[0] * hw[1])
        if self.voxel_selection != "linspace":
            raise ValueError(f"Unsupported voxel_selection={self.voxel_selection}. Only 'linspace' is supported.")
        idx = torch.linspace(0, v - 1, steps=n, device=device).round().long()
        return idx

    def _volume_to_video(self, fmri: torch.Tensor) -> torch.Tensor:
        """Convert (B,1,H,W,D,T) -> (B,1,T,Ht,Wt) pseudo-video."""
        b, c, h, w, d, t = fmri.shape
        if c != 1:
            # handle multi-channel by averaging
            fmri = fmri.mean(dim=1, keepdim=True)

        v = h * w * d
        if self._voxel_idx.numel() == 0 or self._cached_voxel_v != v or self._voxel_idx.device != fmri.device:
            self._voxel_idx = self._build_voxel_idx(v, self.target_hw, device=fmri.device)
            self._cached_voxel_v = v

        # (B,T,V)
        x = fmri.reshape(b, 1, v, t).permute(0, 3, 2, 1).squeeze(-1)
        x = x.index_select(dim=2, index=self._voxel_idx)  # (B,T,Ht*Wt)
        ht, wt = self.target_hw
        x = x.view(b, t, ht, wt)
        x = x.unsqueeze(1)  # (B,1,T,Ht,Wt)
        return x

    def _pad_or_trim_time(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,1,T,H,W)
        b, c, t, h, w = x.shape
        if t == self.num_frames:
            return x
        if t > self.num_frames:
            return x[:, :, : self.num_frames]
        pad = self.num_frames - t
        return F.pad(x, (0, 0, 0, 0, 0, pad))

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify pseudo-video into tubelet patches.

        Args:
            x: (B,1,T,H,W)
        Returns:
            patches: (B, N, t_patch*patch*patch)
        """
        b, c, t, h, w = x.shape
        if t % self.t_patch_size != 0:
            raise ValueError(f"T={t} must be divisible by t_patch_size={self.t_patch_size}")
        if (h % self.patch_size) or (w % self.patch_size):
            raise ValueError(f"H,W={(h,w)} must be divisible by patch_size={self.patch_size}")

        n_tube = t // self.t_patch_size
        patches_per_frame = (h // self.patch_size) * (w // self.patch_size)

        out = []
        for i in range(n_tube):
            x_t = x[:, :, i * self.t_patch_size : (i + 1) * self.t_patch_size]  # (B,1,tt,H,W)
            x_t = x_t.reshape(b, c * self.t_patch_size, h, w)  # (B,tt,H,W)
            u = F.unfold(x_t, kernel_size=self.patch_size, stride=self.patch_size)  # (B, tt*P*P, Np)
            u = u.transpose(1, 2).contiguous()  # (B, Np, 512)
            out.append(u)

        patches = torch.cat(out, dim=1)  # (B, n_tube*Np, 512)
        assert patches.shape[1] == n_tube * patches_per_frame
        return patches

    def forward(self, fmri: torch.Tensor) -> torch.Tensor:
        """Return pooled encoder feature (CLS token) of shape (B, embed_dim)."""
        if fmri.dim() != 6:
            raise ValueError(f"Expected fmri with shape (B,C,H,W,D,T), got {tuple(fmri.shape)}")

        # Convert volume to pseudo-video
        x = self._volume_to_video(fmri)  # (B,1,T,Ht,Wt)
        x = self._pad_or_trim_time(x)  # (B,1,num_frames,Ht,Wt)

        # Normalize per-sample
        x = x - x.mean(dim=(2, 3, 4), keepdim=True)
        x = x / (x.std(dim=(2, 3, 4), keepdim=True) + 1e-6)

        # Patchify -> embed
        patches = self._patchify(x)  # (B, N, 512)
        tok = self.encoder.patch_embed(patches)  # (B, N, D)

        # Pos embeddings (sep spatial + temporal)
        h, w = self.target_hw
        grid_hw = (h // self.patch_size, w // self.patch_size)
        n_tube = self.num_frames // self.t_patch_size
        n_spatial = grid_hw[0] * grid_hw[1]

        pos_s = self.encoder.pos_embed.spatial(grid_hw)  # (1, Nsp, D)
        pos_s = pos_s.repeat(1, n_tube, 1)  # (1, Nsp*n_tube, D)

        pos_t = self.encoder.pos_embed.temporal(n_tube)  # (Tt,1,D)
        pos_t = pos_t.repeat(1, n_spatial, 1).reshape(1, n_tube * n_spatial, -1)

        tok = tok + pos_s + pos_t

        cls = self.encoder.cls_token.expand(tok.shape[0], -1, -1) + self.encoder.cls_token_pos
        x = torch.cat([cls, tok], dim=1)

        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)

        return x[:, 0]  # CLS
