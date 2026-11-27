"""Analyse downloaded Kaggle artifacts and build report-ready outputs.

Usage:
    python local/analyze_results.py --runs path/to/oilspill_runs

The script works from the saved histories, metrics JSON and test predictions.
It does not need the original dataset or a GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

from oilspill.artifacts import build_summary, plot_history  # noqa: E402
from oilspill.config import CLASS_NAMES, PALETTE, SHORT_NAMES, load_json  # noqa: E402
from oilspill.metrics import confusion_from_pixels, metrics_from_confusion, plot_confusion  # noqa: E402


def read_labels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim == 3:
        # A colour prediction: decode the exact palette.
        palette = PALETTE.astype(np.int16)
        packed = (arr[..., 0].astype(np.int32) << 16) | (arr[..., 1].astype(np.int32) << 8) | arr[..., 2].astype(np.int32)
        pal = (palette[:, 0].astype(np.int32) << 16) | (palette[:, 1].astype(np.int32) << 8) | palette[:, 2].astype(np.int32)
        out = np.zeros(arr.shape[:2], dtype=np.uint8)
        for cls, value in enumerate(pal):
            out[packed == value] = cls
        return out
    return arr.astype(np.uint8)


def recompute_test(exp_dir: Path, runs: Path) -> Optional[Dict[str, Any]]:
    pred_dir = exp_dir / "predictions_test"
    gt_dir = runs / "test_gt"
    if not pred_dir.exists() or not gt_dir.exists():
        return None
    cm = np.zeros((5, 5), dtype=np.int64)
    names = sorted(p.stem for p in pred_dir.glob("*.png"))
    missing = []
    for name in names:
        gt_path = gt_dir / f"{name}.png"
        if not gt_path.exists():
            missing.append(name)
            continue
        pred = read_labels(pred_dir / f"{name}.png")
        gt = read_labels(gt_path)
        if pred.shape != gt.shape:
            continue
        cm += confusion_from_pixels(pred, gt)
    if not names or missing:
        print(f"[warn] {exp_dir.name}: {len(missing)} prediction/GT pairs missing")
    return metrics_from_confusion(cm)


def plot_comparison(summary: pd.DataFrame, out: Path) -> None:
    if summary.empty:
        return
    df = summary.copy()
    names = df["experiment"].tolist()
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    width = 0.38
    axes[0].bar(x - width / 2, df["test_miou"], width, label="test mIoU", color="#1f77b4")
    axes[0].bar(x + width / 2, df["test_rare_dice"], width, label="rare-class Dice", color="#ff7f0e")
    axes[0].set_xticks(x, names, rotation=18, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("score")
    axes[0].set_title("Test performance by experiment")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    axes[1].bar(x, df["test_pixel_accuracy"], color="#2ca02c")
    axes[1].set_xticks(x, names, rotation=18, ha="right")
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("pixel accuracy")
    axes[1].set_title("Pixel accuracy (supplementary; sea-dominated)")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out / "test_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    matrix = df[[f"test_dice_{k}" for k in SHORT_NAMES]].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(names) + 2.5))
    im = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5), CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Per-class test Dice")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                        color="white" if matrix[i, j] < 0.55 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out / "per_class_dice_heatmap.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def training_diagnosis(history: List[Dict[str, Any]]) -> str:
    if len(history) < 3:
        return "Too few epochs for a reliable over/underfitting diagnosis."
    train = np.array([float(r.get("train_loss") or np.nan) for r in history])
    val = np.array([float(r.get("val_loss") or np.nan) for r in history])
    if not np.isfinite(val).any():
        return "Validation loss was not recorded."
    best = int(np.nanargmin(val))
    final_gap = val[-1] - val[best] if np.isfinite(val[-1]) else float("nan")
    train_drop = train[0] - train[-1]
    if np.isfinite(final_gap) and final_gap > 0.05 and train_drop > 0.05:
        return (
            f"Validation loss reached its minimum at epoch {best + 1} and then rose by "
            f"{final_gap:.4f} while training loss kept falling; this is an overfitting signature. "
            "The best checkpoint (selected by validation mIoU/rare Dice) is still used for test evaluation."
        )
    if train[-1] > 1.0 and val[-1] > 1.0:
        return (
            "Both training and validation losses remain high, which may indicate underfitting or an "
            "optimisation/loss-scale issue. More epochs or a different LR may be needed."
        )
    return (
        "Validation loss tracked training loss without a large late divergence; the curves suggest "
        "reasonable convergence rather than strong overfitting. Best-checkpoint selection still protects "
        "against late-epoch degradation."
    )


def per_class_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key in SHORT_NAMES:
        rows.append(
            {
                "class": CLASS_NAMES[SHORT_NAMES.index(key)],
                "IoU": (metrics.get("iou") or {}).get(key),
                "Dice/F1": (metrics.get("dice") or {}).get(key),
                "precision": (metrics.get("precision") or {}).get(key),
                "recall": (metrics.get("recall") or {}).get(key),
                "GT pixels": (metrics.get("gt_pixels") or {}).get(key),
                "predicted pixels": (metrics.get("pred_pixels") or {}).get(key),
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    copy = df.copy()
    for col in copy.columns:
        if copy[col].dtype.kind == "f":
            copy[col] = copy[col].map(lambda v: "" if pd.isna(v) else f"{v:.{float_digits}f}")
    try:
        return copy.to_markdown(index=False)
    except Exception:
        return "```\n" + copy.to_csv(index=False) + "```"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, help="Extracted oilspill_runs folder")
    parser.add_argument("--out", default=None, help="Analysis output folder (default: runs/analysis)")
    args = parser.parse_args()

    runs = Path(args.runs)
    if not runs.exists():
        raise FileNotFoundError(runs)
    out = Path(args.out) if args.out else runs / "analysis"
    fig_dir = out / "figures"
    table_dir = out / "tables"
    conf_dir = out / "confusion_matrices"
    failure_dir = out / "failure_cases"
    for folder in (fig_dir, table_dir, conf_dir, failure_dir):
        folder.mkdir(parents=True, exist_ok=True)

    summary = build_summary(runs)
    if summary.empty:
        print("No experiments found.")
        return 1
    summary.to_csv(table_dir / "results_summary.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary[["experiment", "status", "val_miou", "test_miou", "test_pixel_accuracy"]].to_string(index=False))

    exp_root = runs / "experiments"
    exp_dirs = sorted([p for p in exp_root.iterdir() if p.is_dir()])
    recomputed = {}
    per_image_frames = []
    diagnoses = {}

    for exp_dir in exp_dirs:
        name = exp_dir.name
        history = load_json(exp_dir / "history.json", []) or []
        if history:
            plot_history(history, fig_dir / f"training_curves_{name}.png", title=name)
            diagnoses[name] = training_diagnosis(history)

        metrics_test = load_json(exp_dir / "metrics_test.json", None)
        if metrics_test is not None:
            plot_confusion(
                np.array(metrics_test["confusion"]),
                conf_dir / f"{name}_test_normalized.png",
                title=f"{name} — official test (row-normalised)",
                normalize=True,
            )
            recomputed_metrics = recompute_test(exp_dir, runs)
            if recomputed_metrics is not None:
                recomputed[name] = recomputed_metrics
                plot_confusion(
                    np.array(recomputed_metrics["confusion"]),
                    conf_dir / f"{name}_test_recomputed.png",
                    title=f"{name} — recomputed from saved predictions",
                    normalize=True,
                )
                if abs(recomputed_metrics["miou"] - metrics_test["miou"]) > 1e-6:
                    print(
                        f"[warn] {name}: recomputed mIoU {recomputed_metrics['miou']:.6f} differs from "
                        f"metrics_test.json {metrics_test['miou']:.6f}"
                    )

            per_class = per_class_table(metrics_test)
            per_class.insert(0, "experiment", name)
            per_class.to_csv(table_dir / f"per_class_{name}.csv", index=False)

        per_image = exp_dir / "per_image_test.csv"
        if per_image.exists():
            df = pd.read_csv(per_image)
            df.insert(0, "experiment", name)
            per_image_frames.append(df)

    plot_comparison(summary, fig_dir)

    all_per_image = pd.concat(per_image_frames, ignore_index=True) if per_image_frames else pd.DataFrame()
    if not all_per_image.empty:
        all_per_image.to_csv(failure_dir / "per_image_all_experiments.csv", index=False)
        test_miou = summary.set_index("experiment")["test_miou"].to_dict()
        best_name = max(test_miou, key=lambda k: (test_miou[k] if pd.notna(test_miou[k]) else -1))
        best_rows = all_per_image[all_per_image["experiment"] == best_name].copy()
        best_rows["oil_rank"] = best_rows["dice_oil"].rank(method="first", ascending=True)
        best_rows["ship_rank"] = best_rows["dice_ships"].rank(method="first", ascending=True)
        best_rows.sort_values(["dice_oil", "miou"]).to_csv(failure_dir / f"worst_oil_{best_name}.csv", index=False)
        best_rows.sort_values(["lookalike_to_oil", "oil_fp"], ascending=False).to_csv(
            failure_dir / f"lookalike_to_oil_{best_name}.csv", index=False
        )
        if "gt_pixels_ships" in best_rows.columns:
            ships = best_rows[best_rows["gt_pixels_ships"] > 0].sort_values("dice_ships")
            ships.to_csv(failure_dir / f"worst_ships_{best_name}.csv", index=False)
        print(f"Failure analysis written for best test model: {best_name}")

    # ---------------- report draft ----------------
    best_row = summary.sort_values("test_miou", ascending=False).iloc[0]
    best_name = best_row["experiment"]
    best_metrics = load_json(exp_root / best_name / "metrics_test.json", {}) or {}
    best_pc = per_class_table(best_metrics) if best_metrics else pd.DataFrame()

    report = []
    report.append("# Results draft (generated from saved Kaggle artifacts)\n")
    report.append("> All numbers below are computed from the run artifacts in this folder. "
                  "The official test split was evaluated once per final model; no test-based tuning was performed.\n")
    report.append("## 1. Experiment comparison\n")
    cols = ["experiment", "status", "model", "loss", "augmentation", "fine_tuning", "best_epoch",
            "val_miou", "test_miou", "test_rare_dice", "test_pixel_accuracy"]
    report.append(markdown_table(summary[[c for c in cols if c in summary.columns]]) + "\n")
    report.append(
        f"**Highest test mIoU:** `{best_name}` ({float(best_row['test_miou']):.4f}); "
        f"pixel accuracy {float(best_row['test_pixel_accuracy']):.4f}, "
        f"rare-class Dice {float(best_row['test_rare_dice']):.4f}.\n"
    )
    report.append("## 2. Per-class performance of the best test model\n")
    if not best_pc.empty:
        report.append(markdown_table(best_pc) + "\n")
        valid = best_pc.dropna(subset=["IoU"]).sort_values("IoU")
        if not valid.empty:
            worst = valid.iloc[0]
            report.append(
                f"The weakest class is **{worst['class']}** (IoU {worst['IoU']:.4f}, "
                f"Dice {worst['Dice/F1']:.4f}). This is expected from the extreme pixel imbalance: "
                "sea and land dominate the loss, while oil, look-alike and ship regions contain very few pixels. "
                "The class-weighted loss, Dice term and rare-class-aware crops were introduced specifically to "
                "counter this.\n"
            )
    report.append("## 3. Training behaviour and overfitting\n")
    for name in summary["experiment"]:
        report.append(f"- **{name}**: {diagnoses.get(name, 'history unavailable')}")
    report.append(
        "\nBest checkpoints were selected by validation "
        "`0.5 * mIoU + 0.5 * mean Dice(oil, look-alike, ships)`, with early stopping. "
        "Using the test set for model selection was deliberately avoided.\n"
    )
    report.append("## 4. Qualitative results and failure cases\n")
    report.append(
        "Per-experiment qualitative panels are in each experiment's `qualitative/` folder "
        "(SAR input, ground truth, prediction, and red error overlay). "
        "The `failure_cases/` folder ranks test images by oil-spill Dice, look-alike→oil confusion, "
        "ship misses and overall mIoU. Use these panels to discuss the oil/look-alike confusion and "
        "missed small ships required by the assignment.\n"
    )
    if not all_per_image.empty:
        best_rows = all_per_image[all_per_image["experiment"] == best_name]
        worst_oil = best_rows.sort_values("dice_oil").head(5)
        report.append("**Lowest oil-spill Dice (best model):**\n")
        report.append(markdown_table(worst_oil[["name", "dice_oil", "dice_lookalike", "lookalike_to_oil", "oil_fn"]]) + "\n")
        if "gt_pixels_ships" in best_rows.columns:
            ships = best_rows[best_rows["gt_pixels_ships"] > 0].sort_values("dice_ships").head(5)
        else:
            ships = best_rows.head(0)
        if not ships.empty:
            report.append("**Lowest ship Dice (best model; images containing ships):**\n")
            report.append(markdown_table(ships[["name", "dice_ships", "ship_fn", "gt_pixels_ships"]]) + "\n")
    report.append("## 5. Practical notes / limitations\n")
    report.append(
        "- Training used 384×384 rare-class-aware crops and full-resolution 1250×650 sliding-window inference.\n"
        "- U-Net was trained from scratch; DeepLabV3+ used ImageNet-pretrained ResNet-50 weights. "
        "The staged variant froze the encoder, then unfroze `layer4`; the full variant fine-tuned all encoder weights.\n"
        "- The split is reproducible from a fixed seed, but cuDNN benchmarking and GPU nondeterminism can cause "
        "small run-to-run differences.\n"
        "- Validation loss is a tile-level loss over overlapping sliding windows; it is a monitoring signal, "
        "not a substitute for the full-resolution confusion matrix used for the reported metrics.\n"
        "- The test set contains only 110 images, so per-class metrics for rare classes have wide uncertainty.\n"
    )
    (out / "report_results_draft.md").write_text("\n".join(report), encoding="utf-8")

    print(f"\nAnalysis written to: {out}")
    print(" - report_results_draft.md")
    print(" - figures/")
    print(" - tables/")
    print(" - confusion_matrices/")
    print(" - failure_cases/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
