"""Small Vision Transformer for training from scratch on 32x32 CIFAR-10.

The standard ViT-B/16 produces only 2x2=4 patches on 32x32 inputs, which is
too short a sequence for self-attention to be meaningful. This small variant
uses patch size 4 (8x8 = 64 patches) with a pre-LN encoder, following the
architecture of Dosovitskiy et al., "An Image is Worth 16x16 Words" (2020).
"""

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Split the image into patches and linearly embed each one (as a conv)."""

    def __init__(self, patch_size: int = 4, in_ch: int = 3, dim: int = 256):
        super().__init__()
        # 卷积核大小=步长=patch_size：把图切成互不重叠的patch，每块线性映射为dim维向量
        self.proj = nn.Conv2d(in_ch, dim, patch_size, patch_size)

    def forward(self, x):
        # (B, dim, H/p, W/p) -> (B, N, dim): N patch tokens per image
        return self.proj(x).flatten(2).transpose(1, 2)


class ViTSmall(nn.Module):
    # 面向32×32的小型ViT：patch=4得到64个token（标准ViT-B/16只有4个，序列太短），
    # dim=256、6层、8头，约4.77M参数，与ResNet18同量级，用于"小数据上从零训练
    # Transformer"的对照实验

    def __init__(self, num_classes: int = 10, img_size: int = 32, patch_size: int = 4,
                 dim: int = 256, depth: int = 6, heads: int = 8,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2  # 32/4=8，8×8=64个patch
        self.patch_embed = PatchEmbed(patch_size, 3, dim)
        # learnable [CLS] token (its final state feeds the classifier) and
        # positional embeddings (attention itself is position-agnostic)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.pos_drop = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)  # pre-LN: much more stable without warmup
        self.encoder = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        # 流程：切patch -> 前面拼[CLS] -> 加位置编码 -> Transformer编码 -> 用[CLS]分类
        x = self.patch_embed(x)                      # (B, 64, dim)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed  # (B, 65, dim)
        x = self.pos_drop(x)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))  # classify from the [CLS] token


def build_vit_small(num_classes: int = 10, **_) -> nn.Module:
    # 从零训练的ViT-Small对照模型（实验S6/S7）
    return ViTSmall(num_classes)
