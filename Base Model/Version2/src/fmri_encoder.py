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


class PatchEmbed4D(nn.Module):
    """4D Patch Embedding for fMRI data"""
    def __init__(self, img_size=(96, 96, 96, 10), patch_size=(16, 16, 16, 1), in_channels=1, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[i] // patch_size[i] for i in range(4)]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1] * \
                          self.patches_resolution[2] * self.patches_resolution[3]

        self.in_channels = in_channels
        self.embed_dim = embed_dim

        patch_volume = in_channels * patch_size[0] * patch_size[1] * patch_size[2] * patch_size[3]
        self.proj = nn.Linear(patch_volume, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W, D, T = x.shape
        pH, pW, pD, pT = self.patch_size
        if (H % pH) or (W % pW) or (D % pD) or (T % pT):
            raise ValueError(
                f"Input shape {(H, W, D, T)} must be divisible by patch size {(pH, pW, pD, pT)}"
            )

        # (B, C, nH, nW, nD, nT, pH, pW, pD, pT)
        x = x.unfold(2, pH, pH).unfold(3, pW, pW).unfold(4, pD, pD).unfold(5, pT, pT)
        x = x.permute(0, 2, 3, 4, 5, 1, 6, 7, 8, 9).contiguous()
        x = x.view(B, self.num_patches, C * pH * pW * pD * pT)
        x = self.proj(x)  # (B, num_patches, embed_dim)
        x = self.norm(x)
        return x


class fmri_Encoder(nn.Module):
    """fMRI Transformer Encoder"""
    def __init__(self, img_size=(96, 96, 96, 10), patch_size=(16, 16, 16, 1), in_channels=1, embed_dim=24,
                 aggregate_patches=True, aggregation_method='attention', num_heads=8, num_layers=6, dropout=0.1):
        super().__init__()

        self.aggregate_patches = aggregate_patches
        self.aggregation_method = aggregation_method

        # Patch embedding
        self.patch_embed = PatchEmbed4D(img_size=img_size, patch_size=patch_size,
                                       in_channels=in_channels, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        # Positional embedding
        self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, dropout, num_layers)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                  drop=dropout, attn_drop=0., drop_path=dpr[i], norm_layer=nn.LayerNorm)
            for i in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Patch aggregation
        if self.aggregate_patches:
            if self.aggregation_method == 'attention':
                self.aggregate = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            elif self.aggregation_method == 'mean':
                self.aggregate = lambda x: x.mean(dim=1, keepdim=True)
            elif self.aggregation_method == 'weighted_avg':
                self.aggregate_weights = nn.Parameter(torch.ones(num_patches))
                self.aggregate = lambda x: (x * self.aggregate_weights.view(1, -1, 1)).sum(dim=1, keepdim=True)
            else:
                raise ValueError(f"Unknown aggregation method: {aggregation_method}")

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

    def forward(self, x, return_tokens: bool = False):
        """
        Args:
            x: fMRI data of shape (batch_size, channels, height, width, depth, time)
            return_tokens: If True, return (aggregated, tokens) when aggregation is enabled.
        Returns:
            If aggregate_patches is True:
                - return_tokens=False: aggregated features of shape (batch_size, embed_dim)
                - return_tokens=True: (aggregated, tokens) where tokens is (batch_size, num_patches, embed_dim)
            If aggregate_patches is False:
                - return_tokens=False: tokens of shape (batch_size, num_patches, embed_dim)
                - return_tokens=True: (None, tokens)
        """
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)  # (B, num_patches, embed_dim)

        if self.aggregate_patches:
            if self.aggregation_method == 'attention':
                # Use first patch as query for attention aggregation
                query = x[:, :1]  # (B, 1, embed_dim)
                x_agg, _ = self.aggregate(query, x, x)  # (B, 1, embed_dim)
            else:
                x_agg = self.aggregate(x)  # (B, 1, embed_dim)
            x_agg = x_agg.squeeze(1)  # (B, embed_dim)
            if return_tokens:
                return x_agg, x
            return x_agg

        if return_tokens:
            return None, x
        return x  # (B, num_patches, embed_dim)
