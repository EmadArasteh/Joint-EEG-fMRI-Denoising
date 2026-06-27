import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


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


class Block(nn.Module):
    """Transformer block"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                             attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class EEGEncoder(nn.Module):
    """EEG Transformer Encoder with masking"""
    def __init__(self, signal_length=2000, chunk_size=100, num_channels=30, embed_dim=24, depth=6,
                 num_heads=8, mlp_ratio=4.0, drop_rate=0.1, attn_drop_rate=0.1, drop_path_rate=0.1, mask_ratio=0.15):
        super().__init__()

        self.signal_length = signal_length
        self.chunk_size = chunk_size
        self.num_channels = num_channels
        self.num_chunks = signal_length // chunk_size
        self.mask_ratio = mask_ratio

        # Embedding layers
        self.chunk_embed = nn.Linear(chunk_size, embed_dim)
        self.channel_embed = nn.Parameter(torch.zeros(1, num_channels, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_chunks, embed_dim))

        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, qk_scale=None,
                  drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=nn.LayerNorm)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Parameter):
            if m.dim() > 1:
                trunc_normal_(m, std=.02)

    def random_masking(self, x, mask_ratio):
        """
        Perform random masking by per-sample shuffling.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward(self, x, create_masks=True, masks=None):
        """
        Args:
            x: EEG data of shape (batch_size, num_channels, signal_length)
            create_masks: Whether to create random masks during training
            masks: Optional pre-defined boolean mask of shape (batch_size, num_chunks)
                   or (batch_size, num_channels, num_chunks)
        Returns:
            x: Encoded features of shape (batch_size, num_chunks, embed_dim)
            mask: Boolean mask indicating which chunks were masked, expanded to (batch_size, num_channels, num_chunks)
        """
        B, C, L = x.shape

        # Split signal into chunks: (B, C, num_chunks, chunk_size)
        x = x.view(B, C, self.num_chunks, self.chunk_size)

        # Embed chunks: (B, C, num_chunks, embed_dim)
        x = self.chunk_embed(x)

        # Add channel embeddings: (B, C, num_chunks, embed_dim)
        x = x + self.channel_embed

        # Rearrange for transformer: (B * C, num_chunks, embed_dim)
        x = x.view(B * C, self.num_chunks, -1)

        # Add positional embeddings
        x = x + self.pos_embed

        # Create/apply masks
        if create_masks:
            if masks is not None:
                # Support both per-window masks (B, num_chunks) and
                # per-channel masks (B, C, num_chunks).
                if masks.dim() == 2:
                    if masks.shape != (B, self.num_chunks):
                        raise ValueError(
                            f"Expected masks with shape {(B, self.num_chunks)}, got {tuple(masks.shape)}"
                        )
                    mask = masks.unsqueeze(1).expand(-1, C, -1).reshape(B * C, -1)
                elif masks.dim() == 3:
                    if masks.shape != (B, C, self.num_chunks):
                        raise ValueError(
                            f"Expected masks with shape {(B, C, self.num_chunks)}, got {tuple(masks.shape)}"
                        )
                    mask = masks.reshape(B * C, self.num_chunks)
                else:
                    raise ValueError(
                        "masks must have shape (batch_size, num_chunks) or "
                        "(batch_size, num_channels, num_chunks)"
                    )
                mask = mask.to(device=x.device, dtype=torch.bool)
                # IMPORTANT: actually hide masked chunks from the encoder to avoid leakage.
                # Replace masked positions with the learned mask token embedding.
                x = torch.where(mask.unsqueeze(-1), self.mask_token.to(x.dtype), x)
            else:
                # Random masking
                x, mask, ids_restore = self.random_masking(x, self.mask_ratio)
                mask = mask.bool()
                # Add mask tokens
                mask_tokens = self.mask_token.repeat(B * C, self.num_chunks - x.shape[1], 1)
                x = torch.cat([x, mask_tokens], dim=1)
                # Unshuffle
                x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        else:
            # No masking during evaluation
            mask = torch.zeros(B * C, self.num_chunks, device=x.device, dtype=torch.bool)

        # Apply transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # Reshape back: (B, C, num_chunks, embed_dim)
        x = x.view(B, C, self.num_chunks, -1)

        # Expand mask: (B, C, num_chunks)
        mask = mask.view(B, C, self.num_chunks)

        return x, mask
