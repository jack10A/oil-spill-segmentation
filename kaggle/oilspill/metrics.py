"""Pixel-level segmentation metrics and confusion-matrix plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_NAMES, NUM_CLASSES, SHORT_NAMES


def confusion_from_pixels(pred: np.ndarray, target: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Rows = ground truth, columns = prediction."""
    pred = np.asarray(pred).reshape(-1).astype(np.int64)
    target = np.asarray(target).reshape(-1).astype(np.int64)
    valid = (target >= 0) & (target < num_classes) & (pred >= 0) & (pred < num_classes)
    idx = target[valid] * num_classes + pred[valid]
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes).astype(np.int64)


def metrics_from_confusion(cm: np.ndarray) -> Dict:
    """Compute IoU, Dice, precision, recall, accuracy and a composite score.

    Classes absent from the ground truth get NaN for IoU/Dice; mIoU and rare
    Dice use nanmean so they remain meaningful for small validation splits.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    union = gt + pred - tp
    denom_dice = gt + pred

    def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        out = np.full(num.shape, np.nan, dtype=np.float64)
        np.divide(num, den, out=out, where=den > 0)
        return out

    iou = safe_div(tp, union)
    dice = safe_div(2.0 * tp, denom_dice)
    precision = safe_div(tp, pred)
    recall = safe_div(tp, gt)

    present = gt > 0
    miou = float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else 0.0
    rare = dice[1:4]
    rare_dice = float(np.nanmean(rare)) if np.any(~np.isnan(rare)) else 0.0
    composite = 0.5 * miou + 0.5 * rare_dice
    total = cm.sum()
    pixel_accuracy = float(tp.sum() / total) if total > 0 else 0.0

    return {
        "miou": miou,
        "rare_dice": rare_dice,
        "composite": composite,
        "pixel_accuracy": pixel_accuracy,
        "iou": {SHORT_NAMES[i]: (None if np.isnan(iou[i]) else float(iou[i])) for i in range(NUM_CLASSES)},
        "dice": {SHORT_NAMES[i]: (None if np.isnan(dice[i]) else float(dice[i])) for i in range(NUM_CLASSES)},
        "precision": {SHORT_NAMES[i]: (None if np.isnan(precision[i]) else float(precision[i])) for i in range(NUM_CLASSES)},
        "recall": {SHORT_NAMES[i]: (None if np.isnan(recall[i]) else float(recall[i])) for i in range(NUM_CLASSES)},
        "present": {SHORT_NAMES[i]: bool(present[i]) for i in range(NUM_CLASSES)},
        "gt_pixels": {SHORT_NAMES[i]: int(gt[i]) for i in range(NUM_CLASSES)},
        "pred_pixels": {SHORT_NAMES[i]: int(pred[i]) for i in range(NUM_CLASSES)},
        "confusion": cm.astype(np.int64).tolist(),
    }


def add_loss(metrics: Dict, loss: Optional[float]) -> Dict:
    out = dict(metrics)
    out["loss"] = None if loss is None or np.isnan(loss) else float(loss)
    return out


def flatten_metrics(metrics: Dict, prefix: str = "") -> Dict:
    row = {
        f"{prefix}loss": metrics.get("loss"),
        f"{prefix}miou": metrics.get("miou"),
        f"{prefix}rare_dice": metrics.get("rare_dice"),
        f"{prefix}composite": metrics.get("composite"),
        f"{prefix}pixel_accuracy": metrics.get("pixel_accuracy"),
    }
    for key in SHORT_NAMES:
        row[f"{prefix}iou_{key}"] = (metrics.get("iou") or {}).get(key)
        row[f"{prefix}dice_{key}"] = (metrics.get("dice") or {}).get(key)
    return row


def per_image_metrics(pred: np.ndarray, target: np.ndarray, name: str, loss: Optional[float] = None) -> Dict:
    cm = confusion_from_pixels(pred, target)
    metrics = metrics_from_confusion(cm)
    row = {
        "name": name,
        "loss": None if loss is None else float(loss),
        "miou": metrics["miou"],
        "rare_dice": metrics["rare_dice"],
        "pixel_accuracy": metrics["pixel_accuracy"],
    }
    for key in SHORT_NAMES:
        row[f"iou_{key}"] = metrics["iou"][key]
        row[f"dice_{key}"] = metrics["dice"][key]
        row[f"gt_pixels_{key}"] = metrics["gt_pixels"][key]
        row[f"pred_pixels_{key}"] = metrics["pred_pixels"][key]
    # Class-wise error counts used for failure analysis.
    row["oil_fn"] = int(cm[1].sum() - cm[1, 1])
    row["oil_fp"] = int(cm[:, 1].sum() - cm[1, 1])
    row["lookalike_to_oil"] = int(cm[2, 1])
    row["ship_fn"] = int(cm[3].sum() - cm[3, 3])
    row["ship_fp"] = int(cm[:, 3].sum() - cm[3, 3])
    return row


def per_image_table(rows: List[Dict], path: Path) -> None:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def plot_confusion(cm: np.ndarray, path: Path, title: str = "Confusion matrix", normalize: bool = True) -> None:
    cm = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        shown = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0)
    else:
        shown = cm

    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=max(1e-9, shown.max()))
    ax.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=25, ha="right")
    ax.set_yticks(range(NUM_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if normalize:
                text = f"{shown[i, j]:.1%}\n({int(cm[i, j])})"
                colour = "white" if shown[i, j] > 0.5 * shown.max() else "black"
            else:
                text = f"{int(cm[i, j])}"
                colour = "white" if shown[i, j] > 0.5 * shown.max() else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=colour)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
