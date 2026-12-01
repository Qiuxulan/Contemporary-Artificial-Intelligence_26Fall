"""Pretrained ImageNet models for fine-tuning on CIFAR-10.

All models keep their original stems and expect 224x224 inputs (the data
pipeline upsamples CIFAR-10 accordingly). Only the classification head is
replaced. Weighted with ImageNet-1K weights via torchvision.
"""

import torch.nn as nn
from torchvision import models


def build_resnet18_pt(num_classes: int = 10, **_) -> nn.Module:
    model = models.resnet18(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet50_pt(num_classes: int = 10, **_) -> nn.Module:
    model = models.resnet50(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_vgg16_pt(num_classes: int = 10, **_) -> nn.Module:
    model = models.vgg16_bn(weights="DEFAULT")
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model


def build_mobilenet_v2_pt(num_classes: int = 10, **_) -> nn.Module:
    model = models.mobilenet_v2(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def build_vit_b16_pt(num_classes: int = 10, **_) -> nn.Module:
    model = models.vit_b_16(weights="DEFAULT")
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model
