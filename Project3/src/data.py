"""CIFAR-10 data loading: stratified train/val split and augmentation pipelines."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

_NORM_STATS = {"cifar": (CIFAR10_MEAN, CIFAR10_STD),
               "imagenet": (IMAGENET_MEAN, IMAGENET_STD)}


def build_transforms(aug: str = "standard", img_size: int = 32, norm: str = "cifar"):
    """Return (train_transform, eval_transform).

    aug options:
      - "none":     only ToTensor + Normalize (ablation baseline)
      - "standard": RandomCrop(padding) + RandomHorizontalFlip at 32x32,
                    or RandomResizedCrop + flip when upsampling (img_size > 32)
      - "strong":   standard + RandomErasing
    norm: "cifar" uses CIFAR-10 channel stats, "imagenet" uses ImageNet stats
    (the right choice for pretrained backbones).
    """
    mean, std = _NORM_STATS[norm]
    eval_list = []
    if img_size != 32:
        eval_list.append(transforms.Resize((img_size, img_size)))
    eval_list += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    eval_tf = transforms.Compose(eval_list)
    if aug == "none":
        return eval_tf, eval_tf

    # standard：32×32 时用 RandomCrop(32, padding=4)（四周补 4 像素再随机裁回，相当于随机平移）+ 随机水平翻转；224 时用RandomResizedCrop（随机裁一块再缩放到 224）+ 翻转
    spatial = ([transforms.RandomResizedCrop(img_size, scale=(0.64, 1.0)),
                transforms.RandomHorizontalFlip()]
               if img_size != 32 else
               [transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip()])
    train_tf = transforms.Compose(spatial + [
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    if aug == "strong":
        train_tf.transforms.append(
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))
    elif aug != "standard":
        raise ValueError(f"unknown augmentation: {aug}")
    return train_tf, eval_tf


def stratified_split(targets, val_ratio: float, seed: int):
    """Split indices stratified by class so val keeps the class balance."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in np.unique(targets):
        c_idx = np.where(targets == c)[0]
        rng.shuffle(c_idx)
        n_val = int(round(len(c_idx) * val_ratio))
        val_idx.append(c_idx[:n_val])
    val_idx = np.concatenate(val_idx)
    train_idx = np.setdiff1d(np.arange(len(targets)), val_idx)
    return train_idx, val_idx


def get_dataloaders(data_dir: str = "./data", batch_size: int = 128,
                    val_ratio: float = 0.1, seed: int = 42,
                    aug: str = "standard", num_workers: int = 8,
                    img_size: int = 32, norm: str = "cifar"):
    """Build train/val/test loaders.

    The official test set is untouched; the val set is carved out of the
    official 50k training set (default 45k train / 5k val).
    """
    train_tf, eval_tf = build_transforms(aug, img_size, norm)

    # Two instances over the same data: one augmented (train), one clean (val).
    full_train_aug = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    full_train_clean = datasets.CIFAR10(data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_tf)

    train_idx, val_idx = stratified_split(full_train_clean.targets, val_ratio, seed)
    train_set = Subset(full_train_aug, train_idx.tolist())
    val_set = Subset(full_train_clean, val_idx.tolist())

    generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True,
                            drop_last=True, generator=generator),
        "val": DataLoader(val_set, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True),
    }
    return loaders

def denormalize(tensor: torch.Tensor, norm: str = "cifar") -> torch.Tensor:
    """Undo Normalize() for visualization; returns tensor in [0, 1]."""
    mean, std = _NORM_STATS[norm]
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1)
