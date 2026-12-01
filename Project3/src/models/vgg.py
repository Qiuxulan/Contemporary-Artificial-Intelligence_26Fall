"""VGG-16 with BatchNorm, adapted for CIFAR-10.

Reference: Simonyan & Zisserman, "Very Deep Convolutional Networks for
Large-Scale Image Recognition" (2014).
"""

import torch.nn as nn

# VGG16结构配置表：数字=该层卷积的输出通道数，"M"=最大池化（空间减半）
# 13层卷积分5段，通道64->128->256->512->512，共约14.99M参数
VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
             512, 512, 512, "M", 512, 512, 512, "M"]


class VGG(nn.Module):
    # VGG特点：全部用3×3小卷积串行堆叠，无残差连接；
    # 相比ImageNet版，分类头用全局平均池化替代4096维大全连接，适配32×32输入且省参数

    def __init__(self, cfg, num_classes: int = 10):
        super().__init__()
        self.features = self._make_layers(cfg)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # 全局平均池化：HxWx512 -> 1x1x512
            nn.Flatten(),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )
        # Kaiming初始化卷积；BN初始化为恒等变换
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layers(cfg):
        # 按配置表逐层搭建：遇到"M"放池化，否则放卷积+BN+ReLU
        layers, in_ch = [], 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(in_ch, v, 3, padding=1, bias=False),
                           nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                in_ch = v
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.classifier(self.features(x))


def build_vgg16(num_classes: int = 10, **_) -> nn.Module:
    # 从零训练的VGG16（带BN）对照模型
    return VGG(VGG16_CFG, num_classes)
