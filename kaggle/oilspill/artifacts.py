"""Training-history plots and cross-experiment result tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ALL_EXPERIMENTS, CLASS_NAMES, SHORT_NAMES, load_json


def _numeric(history: List[Dict[str, Any]], key: str) -> np.ndarray:
    values = []
    for row in history:
        value = row.get(key)
        try:
            values.append(float(value) if value is not None else np.nan)
        except (TypeError, ValueError):
            values.append(np.nan)
    return np.array(values, dtype=np.float64)


def plot_history(history: List[Dict[str, Any]], path: Path, title: str = "") -> None:
    path = Path(path)
    if not history:
        return
    epochs = _numeric(history, "epoch")
    train_loss = _numeric(history, "train_loss")
    val_loss = _numeric(history, "val_loss")
    miou = _numeric(history, "val_miou")
    rare = _numeric(history, "val_rare_dice")
    composite = _numeric(history, "val_composite")
    score = _numeric(history, "score")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    ax.plot(epochs, train_loss, label="train loss", linewidth=1.8)
    ax.plot(epochs, val_loss, label="validation loss", linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Loss")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, miou, label="val mIoU", linewidth=1.8)
    ax.plot(epochs, rare, label="val rare-class Dice", linewidth=1.8)
    ax.plot(epochs, composite, label="val composite", linewidth=1.8, linestyle="--")
    ax.set_xlabel("epoch")
    ax.set_ylabel("score")
    ax.set_title("Validation segmentation quality")
    ax.grid(alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    colours = {"oil": "#00b7c7", "lookalike": "#d62728", "ships": "#8c564b", "land": "#2ca02c", "sea": "#444444"}
    for key in SHORT_NAMES:
        values = _numeric(history, f"val_dice_{key}")
        if np.isfinite(values).any():
            ax.plot(epochs, values, label=key, linewidth=1.5, color=colours.get(key))
    ax.set_xlabel("epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Per-class validation Dice")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    lr_head = _numeric(history, "lr_head")
    lr_backbone = _numeric(history, "lr_backbone")
    ax.plot(epochs, lr_head, label="head LR", linewidth=1.8)
    if np.isfinite(lr_backbone).any():
        ax.plot(epochs, lr_backbone, label="backbone LR", linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    ax.set_yscale("log")
    ax.set_title("Learning rate")
    ax.grid(alpha=0.25)
    ax.legend()

    finite_score = np.where(np.isfinite(score), score, -np.inf)
    if np.isfinite(finite_score).any() and finite_score.max() > -np.inf:
        best_idx = int(np.argmax(finite_score))
        for ax in axes.ravel():
            ax.axvline(epochs[best_idx], color="black", linestyle=":", linewidth=1.0, alpha=0.6)
    fig.suptitle(title or "Training history", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def _status(exp_dir: Path) -> str:
    done = load_json(exp_dir / "done.json", None)
    if done:
        return str(done.get("status", "completed"))
    status = load_json(exp_dir / "status.json", None)
    if status:
        return str(status.get("status", "partial"))
    return "missing"


def build_summary(output_dir: str | Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    exp_root = output_dir / "experiments"
    rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    if not exp_root.exists():
        return pd.DataFrame()

    for exp_dir in sorted([p for p in exp_root.iterdir() if p.is_dir()]):
        name = exp_dir.name
        history = load_json(exp_dir / "history.json", []) or []
        config = load_json(exp_dir / "experiment_config.json", {}) or {}
        val_best = load_json(exp_dir / "metrics_val_best.json", {}) or {}
        test = load_json(exp_dir / "metrics_test.json", {}) or {}
        training = load_json(exp_dir / "training_summary.json", {}) or {}
        done = load_json(exp_dir / "done.json", {}) or {}
        status = _status(exp_dir)

        best_epoch = done.get("best_epoch")
        if best_epoch is None:
            best_epoch = training.get("best_epoch")
        best_score = done.get("best_score")
        if best_score is None:
            best_score = training.get("best_score")
        duration = training.get("duration_sec")
        if duration is None and history:
            duration = sum(float(r.get("epoch_seconds") or 0) for r in history)

        row = {
            "experiment": name,
            "status": status,
            "model": config.get("model"),
            "loss": config.get("loss"),
            "augmentation": config.get("aug"),
            "fine_tuning": (
                "full"
                if config.get("model") == "deeplabv3plus" and not config.get("freeze_backbone", False)
                else ("frozen->layer4" if config.get("model") == "deeplabv3plus" else "scratch")
            ),
            "best_epoch": best_epoch,
            "selection_score": best_score,
            "val_miou": val_best.get("miou"),
            "val_rare_dice": val_best.get("rare_dice"),
            "val_pixel_accuracy": val_best.get("pixel_accuracy"),
            "test_miou": test.get("miou"),
            "test_rare_dice": test.get("rare_dice"),
            "test_pixel_accuracy": test.get("pixel_accuracy"),
            "parameters": training.get("parameters"),
            "train_minutes": (float(duration) / 60.0) if duration is not None else None,
        }
        for key in SHORT_NAMES:
            row[f"val_iou_{key}"] = (val_best.get("iou") or {}).get(key)
            row[f"test_iou_{key}"] = (test.get("iou") or {}).get(key)
            row[f"test_dice_{key}"] = (test.get("dice") or {}).get(key)
            row[f"test_precision_{key}"] = (test.get("precision") or {}).get(key)
            row[f"test_recall_{key}"] = (test.get("recall") or {}).get(key)
        rows.append(row)

        for key in SHORT_NAMES:
            per_class_rows.append(
                {
                    "experiment": name,
                    "class": key,
                    "class_name": CLASS_NAMES[SHORT_NAMES.index(key)],
                    "test_iou": (test.get("iou") or {}).get(key),
                    "test_dice": (test.get("dice") or {}).get(key),
                    "test_precision": (test.get("precision") or {}).get(key),
                    "test_recall": (test.get("recall") or {}).get(key),
                    "test_gt_pixels": (test.get("gt_pixels") or {}).get(key),
                    "val_iou": (val_best.get("iou") or {}).get(key),
                    "val_dice": (val_best.get("dice") or {}).get(key),
                }
            )

    order = {name: i for i, name in enumerate(ALL_EXPERIMENTS)}
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_order"] = df["experiment"].map(lambda x: order.get(x, 999))
        df = df.sort_values(["_order", "experiment"]).drop(columns=["_order"]).reset_index(drop=True)
    df.to_csv(output_dir / "summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_test.csv", index=False)

    # Markdown report table.
    if not df.empty:
        cols = [
            "experiment", "status", "model", "loss", "augmentation", "fine_tuning",
            "best_epoch", "val_miou", "test_miou", "test_pixel_accuracy",
            "test_dice_oil", "test_dice_lookalike", "test_dice_ships", "test_dice_land",
        ]
        display = df[[c for c in cols if c in df.columns]].copy()
        for col in display.columns:
            if display[col].dtype.kind == "f":
                display[col] = display[col].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
        try:
            table_md = display.to_markdown(index=False)
        except Exception:
            table_md = display.to_csv(index=False)
        lines = [
            "# Experiment summary",
            "",
            "Best checkpoint rule: maximise `0.5 * validation mIoU + 0.5 * mean Dice(oil, look-alike, ships)`; "
            "early stopping patience is stated per experiment. The official test split is evaluated once per final model.",
            "",
            table_md,
            "",
            "See `per_class_test.csv` for per-class IoU/Dice/precision/recall.",
        ]
        (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return df
