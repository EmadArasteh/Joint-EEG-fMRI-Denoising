import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """Truncated normal initialization"""
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)

        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def drop_path(self, x, drop_prob: float = 0., training: bool = False):
        if drop_prob == 0. or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output

    def forward(self, x):
        return self.drop_path(x, self.drop_prob, self.training)


class MLP(nn.Module):
    """MLP block"""
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Multi-head attention"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    """Cross-attention module"""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key_value):
        """
        Args:
            query: (B, N_q, C) - EEG features
            key_value: (B, N_kv, C) - fMRI features (will be used for both key and value)
        """
        B, N_q, C = query.shape
        N_kv = key_value.shape[1]

        q = self.q(query).reshape(B, N_q, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(key_value).reshape(B, N_kv, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N_q, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DecoderBlock(nn.Module):
    """Decoder block with self-attention and cross-attention"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.self_attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                  attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                        attn_drop=attn_drop, proj_drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm3 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.drop_path3 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, eeg_features, fmri_features):
        """
        Args:
            eeg_features: (B, num_chunks, embed_dim)
            fmri_features: Either:
                - (B, embed_dim): a single global fMRI vector
                - (B, N_kv, embed_dim): fMRI token sequence for cross-attention
        """
        # Self-attention on EEG features
        eeg_features = eeg_features + self.drop_path1(self.self_attn(self.norm1(eeg_features)))

        # Cross-attention with fMRI features (vector or tokens).
        if fmri_features.dim() == 2:
            fmri_kv = fmri_features.unsqueeze(1)  # (B, 1, D)
        elif fmri_features.dim() == 3:
            fmri_kv = fmri_features
        else:
            raise ValueError(f"fmri_features must have shape (B,D) or (B,N,D), got {tuple(fmri_features.shape)}")

        eeg_features = eeg_features + self.drop_path2(self.cross_attn(self.norm2(eeg_features), fmri_kv))

        # MLP
        eeg_features = eeg_features + self.drop_path3(self.mlp(self.norm3(eeg_features)))

        return eeg_features


class EEGfMRIDecoder(nn.Module):
    """EEG-fMRI Decoder"""
    def __init__(self, embed_dim=24, num_heads=8, num_layers=6, mlp_ratio=4.0, drop_rate=0.1,
                 attn_drop_rate=0.1, drop_path_rate=0.1, chunk_size=100, num_channels=30, masked_weight=0.85):
        super().__init__()

        self.chunk_size = chunk_size
        self.num_channels = num_channels
        self.masked_weight = masked_weight

        # Decoder blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, qk_scale=None,
                        drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=nn.LayerNorm)
            for i in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # Reconstruction head
        self.reconstruction_head = nn.Linear(embed_dim, chunk_size)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, eeg_features, fmri_features, masks=None, save_flag=False, epoch=None, save_dir=None, save_every=100):
        """
        Args:
            eeg_features: EEG features of shape (batch_size, num_channels, num_chunks, embed_dim)
            fmri_features: fMRI features of shape (batch_size, embed_dim)
            masks: Boolean mask of shape (batch_size, num_channels, num_chunks)
            save_flag: Whether to save decoder features
            epoch: Current epoch number
            save_dir: Directory to save features
            save_every: Save frequency
        Returns:
            reconstructed_eeg: Reconstructed EEG of shape (batch_size, num_channels, signal_length)
        """
        B, C, num_chunks, D = eeg_features.shape

        # Flatten channel and chunk dimensions for transformer: (B, C*num_chunks, D)
        eeg_features = eeg_features.view(B, C * num_chunks, D)

        # Apply masks to EEG features (set masked positions to zero)
        if masks is not None:
            masks_flat = masks.view(B, C * num_chunks)  # (B, C*num_chunks)
            eeg_features = torch.where(masks_flat.unsqueeze(-1), torch.zeros_like(eeg_features), eeg_features)

        # Apply decoder blocks
        for i, block in enumerate(self.decoder_blocks):
            eeg_features = block(eeg_features, fmri_features)

            # Save intermediate features if requested
            if save_flag and epoch is not None and (epoch + 1) % save_every == 0:
                if save_dir is not None:
                    os.makedirs(save_dir, exist_ok=True)
                    features_path = os.path.join(save_dir, f"decoder_block_{i}_epoch_{epoch+1}.pt")
                    torch.save(eeg_features.detach().cpu(), features_path)

        eeg_features = self.norm(eeg_features)

        # Reconstruct chunks: (B, C*num_chunks, chunk_size)
        reconstructed_chunks = self.reconstruction_head(eeg_features)

        # Reshape to final EEG format: (B, C, num_chunks, chunk_size) -> (B, C, signal_length)
        reconstructed_eeg = reconstructed_chunks.view(B, C, num_chunks, self.chunk_size)
        reconstructed_eeg = reconstructed_eeg.view(B, C, num_chunks * self.chunk_size)

        return reconstructed_eeg

    def compute_reconstruction_loss(self, reconstructed_eeg, original_eeg, masks, loss_region="weighted"):
        """
        Compute reconstruction loss with extra weight on masked regions.

        Args:
            reconstructed_eeg: (batch_size, num_channels, signal_length)
            original_eeg: (batch_size, num_channels, signal_length)
            masks: Boolean mask of shape (batch_size, num_channels, num_chunks)

        Returns:
            total_loss: Combined reconstruction loss
            masked_loss: Loss for masked chunks only
            unmasked_loss: Loss for unmasked chunks only
        """
        batch_size, num_channels, signal_length = original_eeg.shape
        num_chunks = signal_length // self.chunk_size

        # Reshape to chunks: (B, C, num_chunks, chunk_size)
        original_chunks = original_eeg.view(batch_size, num_channels, num_chunks, self.chunk_size)
        reconstructed_chunks = reconstructed_eeg.view(batch_size, num_channels, num_chunks, self.chunk_size)

        # Compute loss for all chunks
        all_chunks_loss = F.mse_loss(reconstructed_chunks, original_chunks)

        if masks is not None:
            masks = masks.to(dtype=torch.bool)
            has_masked = bool(masks.any())
            has_unmasked = bool((~masks).any())

            masked_loss = (
                F.mse_loss(reconstructed_chunks[masks], original_chunks[masks])
                if has_masked
                else all_chunks_loss
            )
            unmasked_loss = (
                F.mse_loss(reconstructed_chunks[~masks], original_chunks[~masks])
                if has_unmasked
                else all_chunks_loss
            )

            if loss_region == "masked_only":
                total_loss = masked_loss if has_masked else all_chunks_loss
            elif loss_region == "weighted":
                if has_masked and has_unmasked:
                    total_loss = self.masked_weight * masked_loss + (1 - self.masked_weight) * unmasked_loss
                elif has_masked:
                    total_loss = masked_loss
                else:
                    total_loss = unmasked_loss
            else:
                raise ValueError(f"Unsupported loss_region '{loss_region}'.")
        else:
            # No masked positions (e.g. eval with create_masks=False) or masks is None
            masked_loss = unmasked_loss = all_chunks_loss
            total_loss = all_chunks_loss

        return total_loss, masked_loss, unmasked_loss
