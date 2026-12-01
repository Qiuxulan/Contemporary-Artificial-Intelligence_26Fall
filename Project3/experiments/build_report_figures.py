import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

PALETTE = ["#414B9E", "#9792CB", "#852736", "#E2C99E", "#AA74A0"]
plt.rcParams.update({"axes.prop_cycle": plt.cycler(color=PALETTE)})
CM_CMAP = LinearSegmentedColormap.from_list(
    "palette_cm", ["#f4f5fa", "#9792CB", "#414B9E"])

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "figures"
RUNS = {
    "none": "aug_none_20261118_131409",
    "standard": "aug_standard_20261118_131409",
    "strong": "aug_strong_20261118_131409",
    "cnn_se": "attn_baseline_cnn_se_20261130_022025",
    "resnet": "attn_resnet18_20261130_022025",
    "resnet_se": "attn_resnet18_se_20261130_022025",
    "resnet50": "pt_resnet50_pt_20261118_131133",
}


def read_result(name, filename):
    return json.loads((ROOT / "results" / RUNS[name] / filename).read_text())


def save_figure(figure, filename):
    figure.tight_layout()
    figure.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight")
    plt.close(figure)


def augmentation():
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for name in ("none", "standard", "strong"):
        history = read_result(name, "history.json")
        epochs = [record["epoch"] for record in history]
        axes[0].plot(epochs, [100 * record["train_acc"] for record in history], label=name)
        axes[1].plot(epochs, [100 * record["val_acc"] for record in history], label=name)
        axes[2].plot(epochs, [record["val_loss"] for record in history], label=name)
    for axis, title, label in zip(axes, ("Training accuracy", "Validation accuracy", "Validation loss"),
                                  ("Accuracy (%)", "Accuracy (%)", "Cross-entropy")):
        axis.set(xlabel="Epoch", ylabel=label, title=title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    save_figure(figure, "augmentation.png")


def attention():
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for name, label in (("standard", "CNN"), ("cnn_se", "CNN + SE"),
                        ("resnet", "ResNet18"), ("resnet_se", "ResNet18 + SE")):
        history = read_result(name, "history.json")
        axes[0].plot([record["epoch"] for record in history],
                     [100 * record["val_acc"] for record in history], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Validation accuracy (%)", ylim=(85, 96),
                title="Validation curves (85-96% detail)")
    axes[0].legend(fontsize=8)
    classes = ["cat", "bird", "dog", "airplane"]
    positions = np.arange(len(classes))
    for offset, name, label in ((-0.2, "standard", "CNN"), (0.2, "cnn_se", "CNN + SE")):
        scores = read_result(name, "eval.json")["per_class_acc"]
        bars = axes[1].bar(positions + offset, [100 * scores[name] for name in classes],
                           width=0.4, label=label, color=PALETTE[0] if offset < 0 else PALETTE[1])
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[1].set(xticks=positions, xticklabels=classes, ylim=(0, 115),
                ylabel="Test accuracy (%)", title="CNN: selected class accuracies")
    axes[1].legend(fontsize=8)
    save_figure(figure, "attention.png")


def confusion():
    classes = list(read_result("standard", "eval.json")["per_class_acc"])
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained")
    for axis, name, title in zip(axes, ("standard", "resnet", "resnet50"),
                                 ("CNN (standard)", "ResNet18 (scratch)", "ResNet50 (pretrained)")):
        result = read_result(name, "eval.json")
        matrix = np.array(result["confusion_matrix"])
        image = axis.imshow(matrix, cmap=CM_CMAP, vmin=0, vmax=1000)
        axis.set(xticks=range(10), xticklabels=classes, yticks=range(10), yticklabels=classes,
                 xlabel="Predicted", ylabel="True",
                 title=f"{title}\nOverall accuracy: {100 * result['overall_acc']:.2f}%")
        axis.tick_params(axis="both", labelsize=7)
        plt.setp(axis.get_xticklabels(), rotation=55, ha="right")
        for row in range(10):
            for column in range(10):
                label = str(matrix[row, column])
                if row == column:
                    accuracy = 100 * matrix[row, column] / matrix[row].sum()
                    label += f"\n({accuracy:.1f}%)"
                axis.text(column, row, label, ha="center", va="center",
                          fontsize=6, color="white" if matrix[row, column] > 500 else "black")
    figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    figure.savefig(OUTPUT / "confusion.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def gradcam_examples():
    figure, axes = plt.subplots(3, 2, figsize=(9, 6.6))
    sources = (
        ("gradcam_baseline_cnn_20261130_021958", (0, 5, 6), "CNN"),
        ("gradcam_resnet50_pt_20261130_021958", (1, 9, 11), "ResNet50"),
    )
    for column, (folder, rows, label) in enumerate(sources):
        pixels = plt.imread(ROOT / "results" / folder / "gradcam.png")
        for panel, row in enumerate(rows):
            top = 41 + row * 325
            bottom = min(pixels.shape[0], top + 310)
            axes[panel, column].imshow(pixels[top:bottom])
            axes[panel, column].axis("off")
        axes[0, column].set_title(label + ": input | Grad-CAM", fontsize=11)
    save_figure(figure, "gradcam_examples.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    augmentation()
    attention()
    confusion()
    gradcam_examples()
    print(f"报告配图已保存到 {OUTPUT}")


if __name__ == "__main__":
    main()
