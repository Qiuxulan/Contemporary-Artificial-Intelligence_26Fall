"""MobileNetV2 adapted for CIFAR-10 (first conv stride 1).

Reference: Sandler et al., "MobileNetV2: Inverted Residuals and Linear
Bottlenecks" (2018). Built on the torchvision implementation; the stem
stride is changed from 2 to 1 so 32x32 inputs keep enough resolution.
"""

import torch.nn as nn
from torchvision.models import mobilenet_v2


def build_mobilenet_v2(num_classes: int = 10, pretrained: bool = False, **_) -> nn.Module:
    weights = "DEFAULT" if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.features[0][0] = nn.Conv2d(3, 32, 3, 1, 1, bias=False)  # stride 2 -> 1
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
