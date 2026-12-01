"""General utilities: reproducibility, device selection, meters, checkpointing."""

import json
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds so that results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False # 同seed重跑可能有小数点后几位的抖动到那时训练速度加快
    torch.backends.cudnn.benchmark = True  # faster on fixed-size inputs (32x32) cuDNN GPU加速库


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AverageMeter:
    """Tracks a running average (e.g. loss or accuracy over an epoch)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)


def save_checkpoint(state: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


class HistoryLogger:
    """Appends per-epoch metrics to history.json and history.csv."""

    FIELDS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]

    def __init__(self, out_dir: str) -> None:
        self.out_dir = out_dir
        self.records: list[dict] = []
        self.csv_path = os.path.join(out_dir, "history.csv")
        with open(self.csv_path, "w") as f:
            f.write(",".join(self.FIELDS) + "\n")

    def log(self, record: dict) -> None:
        self.records.append(record)
        with open(self.csv_path, "a") as f:
            f.write(",".join(f"{record[k]:.6f}" if isinstance(record[k], float) else str(record[k]) for k in self.FIELDS) + "\n")
        with open(os.path.join(self.out_dir, "history.json"), "w") as f:
            json.dump(self.records, f, indent=2)
