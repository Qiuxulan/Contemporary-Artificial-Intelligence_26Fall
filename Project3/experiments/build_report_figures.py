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
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.5),
                                gridspec_kw={"width_ratios": (1.1, 1.5, 1.3)})
    models = (("standard", "CNN"), ("cnn_se", "CNN + SE"),
              ("resnet", "ResNet18"), ("resnet_se", "ResNet18 + SE"))
    best_validation, test_scores, minimum_scores = [], [], []
    for name, label in models:
        history = read_result(name, "history.json")
        result = read_result(name, "eval.json")
        best_validation.append(100 * max(record["val_acc"] for record in history))
        test_scores.append(100 * result["overall_acc"])
        minimum_scores.append(100 * min(result["per_class_acc"].values()))
        axes[0].plot([record["epoch"] for record in history],
                     [100 * record["val_acc"] for record in history], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Validation accuracy (%)", ylim=(85, 96),
                title="Validation curves")
    axes[0].legend(fontsize=10)
    positions = np.arange(len(models))
    for offset, scores, label, color in (
        (-0.24, best_validation, "Best validation", PALETTE[0]),
        (0, test_scores, "Test", PALETTE[1]),
        (0.24, minimum_scores, "Minimum class (cat)", PALETTE[2]),
    ):
        bars = axes[1].barh(positions + offset, scores, height=0.22,
                            label=label, color=color)
        axes[1].bar_label(bars, fmt="%.2f%%", fontsize=10, padding=3)
    labels = [label for name, label in models]
    axes[1].set(yticks=positions, yticklabels=labels, xlim=(0, 115),
                xlabel="Accuracy (%)", title="Overall and minimum-class accuracy")
    axes[1].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=10, ncol=3,
                  loc="lower center", bbox_to_anchor=(0.5, 1))
    axes[1].grid(axis="x", alpha=0.2)
    classes = ["cat", "bird", "dog", "airplane"]
    positions = np.arange(len(classes))
    for offset, name, label in ((-0.2, "standard", "CNN"), (0.2, "cnn_se", "CNN + SE")):
        scores = read_result(name, "eval.json")["per_class_acc"]
        bars = axes[2].bar(positions + offset, [100 * scores[name] for name in classes],
                           width=0.4, label=label, color=PALETTE[0] if offset < 0 else PALETTE[1])
        axes[2].bar_label(bars, fmt="%.1f", fontsize=9,
                          padding=3 if offset < 0 else 20)
    axes[2].set(xticks=positions, xticklabels=classes, ylim=(0, 130),
                ylabel="Test accuracy (%)", title="CNN: selected class accuracies")
    axes[2].legend(fontsize=10)
    for axis in axes:
        axis.tick_params(labelsize=11)
        axis.xaxis.label.set_fontsize(11)
        axis.yaxis.label.set_fontsize(11)
        axis.title.set_fontsize(11)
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
