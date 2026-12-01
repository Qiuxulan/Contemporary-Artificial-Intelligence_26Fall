"""Baseline CNN designed from scratch for CIFAR-10 (basic requirement).

Three conv blocks (2x conv-BN-ReLU + maxpool + dropout each), then an MLP
head with BatchNorm and Dropout for regularization.
"""

import torch
import torch.nn as nn

from .attention import SEBlock


class ConvBlock(nn.Module):
    """Two stacked conv3x3 -> BN -> ReLU layers followed by maxpool and dropout.

    With use_se=True, an SE attention block is applied after the second conv.
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float, use_se: bool = False):
        super().__init__()
        layers = [
            # 两次 3×3 卷积堆叠：感受野等效 5×5 大核，但参数更少、非线性更强
            # padding=1 保持空间尺寸不变；bias=False 因为紧跟的 BN 自带偏置，避免冗余
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),   # 批归一化：稳定训练、加速收敛
            nn.ReLU(inplace=True),    # 非线性激活
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if use_se:
            # 可选的SE通道注意力（注意力消融实验用），插在池化之前
            layers.append(SEBlock(out_ch))
        layers += [
            nn.MaxPool2d(2),      # 2×2最大池化：空间尺寸减半，扩大感受野
            nn.Dropout(dropout),  # 随机丢弃部分激活，防止过拟合（越深层比率越高）
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BaselineCNN(nn.Module):
    """CNN 基线：三个卷积块做特征提取，MLP 分类头输出 10 类分数。

    空间尺寸 32->16->8->4，通道数 3->64->128->256（空间换语义的金字塔结构），
    Dropout 比率逐层递增（0.2->0.3->0.4->0.5），越深层正则越强。
    """

    def __init__(self, num_classes: int = 10, use_se: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64, 0.2, use_se),     # 32x32 -> 16x16
            ConvBlock(64, 128, 0.3, use_se),   # 16x16 -> 8x8
            ConvBlock(128, 256, 0.4, use_se),  # 8x8  -> 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),  # 256×4×4特征图拉平为4096维向量
            # 4096 ->512的全连接层约占全模型2/3的参数量（~2.1M）
            nn.Linear(256 * 4 * 4, 512, bias=False),
            nn.BatchNorm1d(512),   # 全连接层用一维BN
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),       # 分类头参数量最大，Dropout也最强
            nn.Linear(512, num_classes),  # 输出10个类别的原始分数（logits）
        )
        self._init_weights()

    def _init_weights(self):
        # Kaiming初始化卷积层（配合ReLU保持信号尺度）；BN初始化为恒等变换
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)   # gamma=1
                nn.init.zeros_(m.bias)    # beta=0

    def forward(self, x):
        return self.classifier(self.features(x))


def build_baseline_cnn(num_classes: int = 10, **_) -> nn.Module:
    # 基础模型 不带注意力的CNN基线
    return BaselineCNN(num_classes)


def build_baseline_cnn_se(num_classes: int = 10, **_) -> nn.Module:
    # 注意力消融模型 同一结构，每个卷积块插入SE通道注意力
    return BaselineCNN(num_classes, use_se=True)
