"""Squeeze-and-Excitation (SE) attention module.

Reference: Hu et al., "Squeeze-and-Excitation Networks" (2018). SE recalibrates
channel responses by learning per-channel importance weights from global
average-pooled features.
"""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Channel attention: learns a 0-1 importance weight per channel.

    The block has a squeeze-then-excite bottleneck MLP whose parameters are
    only 2*C^2/reduction, so it adds negligible cost to the backbone.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # 打分器：C -> C/reduction -> C 的瓶颈 MLP，输出每通道 0~1 的缩放系数
        # 压缩成瓶颈是为了学习通道间的共性规律并控制参数量；
        # max(..., 8) 保证通道数很少时瓶颈不至于过窄
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),  # 压缩：C 维 -> C/16 维
            nn.ReLU(inplace=True),                               # 非线性
            nn.Linear(max(channels // reduction, 8), channels),  # 还原：回到 C 维，每通道一个分数
            nn.Sigmoid(),                                        # 压到 0~1：0=关闭该通道，1=全保留
        )

    def forward(self, x):
        # Squeeze：对 H、W 做全局平均，C×H×W 特征图 -> C 个数（每通道的总体响应强度）
        scale = self.fc(x.mean(dim=(2, 3)))
        # Excitation：C 个权重逐通道乘回原特征图（广播到 H×W），重要通道放大、次要通道压低
        return x * scale.view(x.size(0), -1, 1, 1)
