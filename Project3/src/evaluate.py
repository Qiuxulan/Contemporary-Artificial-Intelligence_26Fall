"""Evaluation on the test set: overall & per-class accuracy, confusion
matrix, and misclassified-sample collection."""

import numpy as np
import torch


@torch.no_grad()
def predict_all(model, loader, device):
    """Return (images, targets, preds, confidences) for a whole loader."""
    model.eval()
    all_imgs, all_targets, all_preds, all_confs = [], [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            probs = torch.softmax(model(images), dim=1)
        confs, preds = probs.max(dim=1)
        all_imgs.append(images.cpu())
        all_targets.append(targets)
        all_preds.append(preds.cpu())
        all_confs.append(confs.cpu())
    return (torch.cat(all_imgs), torch.cat(all_targets),
            torch.cat(all_preds), torch.cat(all_confs))

# 混淆矩阵
def confusion_matrix_np(targets: np.ndarray, preds: np.ndarray, num_classes: int = 10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (targets, preds), 1)
    return cm


def evaluate(model, loader, device, classes, max_miscls: int = 25):
    """Full test-set evaluation.

    Returns a dict with overall/per-class accuracy, the confusion matrix,
    and up to `max_miscls` misclassified samples (highest confidence first)
    for visual error analysis.
    """
    images, targets, preds, confs = predict_all(model, loader, device)
    targets, preds = targets.numpy(), preds.numpy()

    cm = confusion_matrix_np(targets, preds, len(classes))
    per_class_acc = np.diag(cm) / cm.sum(axis=1)
    overall_acc = float(np.diag(cm).sum() / cm.sum())

    mis_mask = preds != targets
    mis_idx = np.where(mis_mask)[0]
    # show the most confident mistakes first — usually the most informative
    mis_idx = mis_idx[np.argsort(-confs.numpy()[mis_idx])][:max_miscls]
    misclassified = [{
        "image": images[i], "true": classes[targets[i]],
        "pred": classes[preds[i]], "confidence": float(confs[i]),
    } for i in mis_idx]

    # top confused class pairs, useful for the report's error analysis
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    top_confusions = [
        {"true": classes[t], "pred": classes[p], "count": int(cm_off[t, p])}
        for t, p in np.dstack(np.unravel_index(np.argsort(-cm_off, axis=None), cm_off.shape))[0]
        if cm_off[t, p] > 0
    ][:10]

    return {
        "overall_acc": overall_acc,
        "per_class_acc": {c: float(a) for c, a in zip(classes, per_class_acc)},
        "confusion_matrix": cm,
        "misclassified": misclassified,
        "top_confusions": top_confusions,
        "n_test": int(cm.sum()),
    }
