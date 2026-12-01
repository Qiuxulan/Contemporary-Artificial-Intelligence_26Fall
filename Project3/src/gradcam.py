"""Grad-CAM: gradient-weighted class activation maps.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization" (2016). The activation map of a target conv
layer is weighted by the gradients of the class score flowing into it, giving
a coarse localization of the regions the model looks at.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import denormalize


def find_last_conv(model: nn.Module) -> nn.Module:
    """Default Grad-CAM target: the last Conv2d in the network."""
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("no Conv2d found; pass an explicit target layer")
    return convs[-1]


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)  # 前向+反向记录
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    @torch.enable_grad()
    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        """x: (1, C, H, W). Returns (cam as HxW numpy in [0,1], predicted class)."""
        logits = self.model(x)
        pred = int(logits.argmax(1))
        if class_idx is None:
            class_idx = pred
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # 本实验ResNet50的224输入对应7×7响应，CNN的32输入对应8×8响应
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)     # (1,C,1,1)
        cam = torch.relu((weights * self.activations).sum(1))       # (1,h,w)
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:],
                            mode="bilinear", align_corners=False)[0, 0]
        cam = cam / (cam.amax() + 1e-8)
        return cam.detach().cpu().numpy(), pred


def plot_gradcam(items: list[dict], out_path: str, norm: str = "cifar") -> None:
    """One row per sample: input image | Grad-CAM overlay, with title."""
    jet = matplotlib.colormaps["jet"]
    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(4.5, 2.2 * n))
    if n == 1:
        axes = axes[None, :]
    for row, item in enumerate(items):
        img = denormalize(item["image"], norm).permute(1, 2, 0).numpy()
        heat = jet(item["cam"])[..., :3]
        overlay = 0.55 * img + 0.45 * heat
        overlay = (overlay - overlay.min()) / (overlay.max() - overlay.min() + 1e-8)
        axes[row, 0].imshow(img)
        axes[row, 0].set_ylabel(item["title"], fontsize=8)
        axes[row, 0].set_xticks([]); axes[row, 0].set_yticks([])
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_xticks([]); axes[row, 1].set_yticks([])
    axes[0, 0].set_title("input", fontsize=9)
    axes[0, 1].set_title("Grad-CAM overlay", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
