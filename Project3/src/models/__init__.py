"""Model registry — add new architectures here and they become available
to `main.py --model <name>` everywhere."""

import torch.nn as nn

from .baseline_cnn import build_baseline_cnn, build_baseline_cnn_se
from .mobilenet import build_mobilenet_v2
from .pretrained import (build_mobilenet_v2_pt, build_resnet18_pt,
                         build_resnet50_pt, build_vgg16_pt, build_vit_b16_pt)
from .resnet import build_resnet18, build_resnet18_se
from .vgg import build_vgg16
from .vit import build_vit_small

MODEL_REGISTRY = {
    # trained from scratch on 32x32
    "baseline_cnn": build_baseline_cnn,
    "resnet18": build_resnet18,
    "vgg16": build_vgg16,
    "mobilenet_v2": build_mobilenet_v2,
    "vit_small": build_vit_small,
    # with SE attention
    "baseline_cnn_se": build_baseline_cnn_se,
    "resnet18_se": build_resnet18_se,
    # ImageNet-pretrained, fine-tuned on 224x224 (use --img_size 224)
    "resnet18_pt": build_resnet18_pt,
    "resnet50_pt": build_resnet50_pt,
    "vgg16_pt": build_vgg16_pt,
    "mobilenet_v2_pt": build_mobilenet_v2_pt,
    "vit_b16_pt": build_vit_b16_pt,
}


def get_model(name: str, num_classes: int = 10, **kwargs) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model '{name}', choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)
