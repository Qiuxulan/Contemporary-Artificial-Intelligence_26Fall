"""ResNet-18 adapted for CIFAR-10 (3x3 stem, no initial maxpool).

Reference: He et al., "Deep Residual Learning for Image Recognition" (2015).
"""

import torch.nn as nn

from .attention import SEBlock


class BasicBlock(nn.Module):
    # 残差块：输出 = ReLU(F(x) + shortcut(x))
    # 旁路让梯度可经恒等路径直接回传，使深网络可稳定优化；
    # 网络只需学习相对恒等映射的"残差"F(x)，层学不动时退化为直通也不会更差

    expansion = 1  # 输出通道 = out_ch × expansion；为ResNet-50的bottleneck块(×4)预留的接口

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)  # stride=2时负责降采样
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # 可选SE通道注意力，插在旁路相加之前（只重标定残差分支）；
        # 不加SE时用恒等模块占位，同一结构零成本切换
        self.se = SEBlock(out_ch * self.expansion) if use_se else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

        # 旁路：形状一致时直连；降采样或通道变化时用1×1卷积对齐形状，否则无法相加
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch * self.expansion),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))  # 注意：第二个卷积后先不激活
        out = self.se(out)
        return self.relu(out + self.shortcut(x))  # 与旁路相加后再统一过ReLU


class ResNet(nn.Module):
    # CIFAR版ResNet：3×3 stem（不降采样）+ 4个残差阶段 + 全局平均池化分类
    # 与ImageNet版区别：去掉7×7 stride=2卷积和初始maxpool（32×32小图经不起连续降采样）

    def __init__(self, block, layers, num_classes: int = 10, use_se: bool = False):
        super().__init__()
        self.in_ch = 64   # 跟踪当前通道数，供_make_layer逐阶段更新
        self.use_se = use_se
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 4个阶段：通道64->128->256->512，空间32->16->8->4（每阶段首块stride=2降采样）
        self.layer1 = self._make_layer(block, 64, layers[0], 1)
        self.layer2 = self._make_layer(block, 128, layers[1], 2)
        self.layer3 = self._make_layer(block, 256, layers[2], 2)
        self.layer4 = self._make_layer(block, 512, layers[3], 2)
        self.pool = nn.AdaptiveAvgPool2d(1)          # 全局平均池化：HxWx512 -> 1x1x512，任意输入尺寸均可
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Kaiming初始化卷积（配合ReLU保持信号尺度）；BN初始化为恒等变换
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, block, out_ch, n_blocks, stride):
        # 堆叠n_blocks个残差块：首块用stride降采样，其余块stride=1保持形状
        layers = [block(self.in_ch, out_ch, stride, self.use_se)]
        self.in_ch = out_ch * block.expansion
        layers += [block(self.in_ch, out_ch, 1, self.use_se) for _ in range(n_blocks - 1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        return self.fc(self.pool(out).flatten(1))


def build_resnet18(num_classes: int = 10, **_) -> nn.Module:
    # 从零训练的对照模型：4个阶段各2个残差块，共18层（1+8×2+1）
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)


def build_resnet18_se(num_classes: int = 10, **_) -> nn.Module:
    # 注意力消融模型：同一结构，每个残差块插入SE通道注意力
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, use_se=True)
