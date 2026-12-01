"""Figure generation: training curves, confusion matrix, misclassified
sample grid, and cross-architecture comparison plots."""

import os

import matplotlib
matplotlib.use("Agg")  # headless server, no display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .data import denormalize

# 统一配色：曲线按顺序取色，柱状图用第一个颜色
PALETTE = ["#414B9E", "#9792CB", "#852736", "#E2C99E", "#AA74A0"]
# 混淆矩阵渐变：低值浅色，高值渐变到配色
CM_CMAP = LinearSegmentedColormap.from_list(
    "palette_cm", ["#f4f5fa", "#9792CB", "#414B9E"])

plt.rcParams.update({"figure.dpi": 150, "font.size": 9,
                     "axes.prop_cycle": plt.cycler(color=PALETTE)})


def plot_curves(history: list[dict], out_path: str, title: str = "") -> None:
    """Loss and accuracy curves for train/val over epochs."""
    epochs = [r["epoch"] for r in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, [r["train_loss"] for r in history], label="train")
    ax1.plot(epochs, [r["val_loss"] for r in history], label="val")
    ax1.set(xlabel="epoch", ylabel="loss", title="Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, [r["train_acc"] for r in history], label="train")
    ax2.plot(epochs, [r["val_acc"] for r in history], label="val")
    ax2.set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    ax2.legend(); ax2.grid(alpha=0.3)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=CM_CMAP)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set(xticks=range(len(classes)), yticks=range(len(classes)),
           xticklabels=classes, yticklabels=classes,
           xlabel="predicted", ylabel="true", title="Confusion matrix (test set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(misclassified: list[dict], out_path: str, ncols: int = 5,
                       norm: str = "cifar") -> None:
    """Grid of misclassified test images with true/pred labels."""
    n = len(misclassified)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2 * ncols, 2.3 * nrows))
    for ax, item in zip(np.ravel(axes), misclassified):
        img = denormalize(item["image"], norm).permute(1, 2, 0).numpy()
        ax.imshow(img)
        ax.set_title(f"true: {item['true']}\npred: {item['pred']} ({item['confidence']:.2f})",
                     fontsize=7)
        ax.axis("off")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Misclassified test samples (most confident mistakes first)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_arch_comparison(histories: dict[str, list[dict]], results: dict[str, dict],
                         out_path: str) -> None:
    """Compare architectures: val-accuracy curves + final test accuracy bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    for name, hist in histories.items():
        ax1.plot([r["epoch"] for r in hist], [r["val_acc"] for r in hist], label=name)
    ax1.set(xlabel="epoch", ylabel="val accuracy", title="Validation accuracy curves")
    ax1.legend(); ax1.grid(alpha=0.3)

    names = list(results)
    accs = [results[n]["overall_acc"] for n in names]
    bars = ax2.bar(names, accs, color=PALETTE[0])
    ax2.bar_label(bars, fmt="%.4f")
    ax2.set(ylabel="test accuracy", title="Test accuracy by architecture",
            ylim=(min(accs) - 0.05, 1.0))
    plt.setp(ax2.get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
