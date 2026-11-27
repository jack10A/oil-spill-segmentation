"""Build the self-contained Kaggle notebook from the `oilspill` package.

Usage:
    python kaggle/build_notebook.py

The generated notebook writes the package to /kaggle/working/oilspill, then
runs the documented experiments, evaluates the official test split and zips
the artifacts.  No external code dataset is required.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "oilspill"
OUT = ROOT / "oil_spill_training.ipynb"

MODULES = [
    "__init__.py",
    "config.py",
    "metrics.py",
    "losses.py",
    "models.py",
    "data.py",
    "inference.py",
    "train.py",
    "artifacts.py",
    "evaluation.py",
    "cli.py",
    "__main__.py",
]


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


HEADER = """# Assignment 2 — Oil Spill Semantic Segmentation (Kaggle training)

This notebook is self-contained: the next cells write the `oilspill` package to
`/kaggle/working/oilspill`, then run the full pipeline. **No external code
dataset is required.**

## Before running

1. Add the dataset **`nabilsherif/oil-spill`** to this notebook (Add Data → search the name).
2. Enable **Internet** in the notebook settings (needed to download the
   ImageNet-pretrained ResNet-50 weights for DeepLabV3+). If Internet is not
   available, attach the torchvision `resnet50-11ad3fa6.pth` file as a Kaggle
   dataset and point `TORCH_HOME` at its folder before running.
3. Run all cells, or use **Save Version → Save & Run All (Commit)** for a
   clean background run. Outputs are written to `/kaggle/working/oilspill_runs`.
4. If a run is interrupted, re-run the notebook: finished experiments are
   skipped and partial experiments resume from `last.pt`.

## Experiments

| Name | Model | Loss | Augmentation | Fine-tuning |
|---|---|---|---|---|
| `unet_ce_dice` | U-Net from scratch | class-weighted CE + Dice | standard | scratch |
| `unet_focal_dice` | U-Net from scratch | Focal + Dice | standard (same as above) | scratch |
| `deeplab_head_ce_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | class-weighted CE + Dice | standard | frozen → unfreeze layer4 |
| `deeplab_full_ce_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | class-weighted CE + Dice | standard | full fine-tune |
| `deeplab_full_focal_dice` | DeepLabV3+ / ResNet-50 (ImageNet) | Focal + Dice | strong | full fine-tune |

The first four are the mandatory experiments (two per model). The fifth is an
optional best-accuracy recipe. Comparisons are fair where they are meant to be:
the two U-Net runs use the same architecture and augmentation and differ only
in loss; `deeplab_head_ce_dice` and `deeplab_full_ce_dice` use the same loss and
augmentation and differ only in fine-tuning strategy.

**Model selection:** the best checkpoint maximises
`0.5 * validation mIoU + 0.5 * mean Dice(oil, look-alike, ships)` — a
class-sensitive rule that does not let the large sea class hide rare-class
failures. The official test split is never used for tuning; it is evaluated
once per final model.
"""

CONFIG = '''# ---------------------------------------------------------------------------
# Configuration — edit only this cell
# ---------------------------------------------------------------------------
DATA_ROOT = "/kaggle/input/oil-spill"          # auto-detects the nested oil-spill/oil-spill folder
OUTPUT_DIR = "/kaggle/working/oilspill_runs"
SEED = 42
VAL_FRACTION = 0.15
NUM_WORKERS = 4

# Training budget for the whole run. Evaluation + zipping need a little time after this.
MAX_TOTAL_HOURS = 9.5

# Set True for a quick 1-epoch pipeline check (writes to a separate folder).
SMOKE_TEST = False

EXPERIMENTS_TO_RUN = [
    "unet_ce_dice",
    "unet_focal_dice",
    "deeplab_head_ce_dice",
    "deeplab_full_ce_dice",
    "deeplab_full_focal_dice",   # optional best-accuracy recipe
]

# Optional per-experiment overrides (None = use the value in config.py)
EPOCHS = {name: None for name in EXPERIMENTS_TO_RUN}
BATCH_SIZES = {
    "unet_ce_dice": 16,
    "unet_focal_dice": 16,
    "deeplab_head_ce_dice": 8,
    "deeplab_full_ce_dice": 8,
    "deeplab_full_focal_dice": 8,
}

if SMOKE_TEST:
    OUTPUT_DIR = "/kaggle/working/oilspill_runs_smoke"
    MAX_TOTAL_HOURS = 1.0
    EXPERIMENTS_TO_RUN = ["unet_ce_dice", "deeplab_head_ce_dice"]
    EPOCHS = {name: 1 for name in EXPERIMENTS_TO_RUN}

print("DATA_ROOT   =", DATA_ROOT)
print("OUTPUT_DIR  =", OUTPUT_DIR)
print("EXPERIMENTS =", EXPERIMENTS_TO_RUN)
print("SMOKE_TEST  =", SMOKE_TEST)
'''

SETUP = '''# ---------------------------------------------------------------------------
# Environment / imports
# ---------------------------------------------------------------------------
import sys, os, time, json, zipfile
from pathlib import Path

# Make sure a re-run picks up the freshly written package.
for _m in [m for m in sys.modules if m == "oilspill" or m.startswith("oilspill.")]:
    del sys.modules[_m]
sys.path.insert(0, "/kaggle/working")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display, Image as IPImage, Markdown

from oilspill.config import CLASS_NAMES, SHORT_NAMES, PALETTE, MANDATORY_EXPERIMENTS, ALL_EXPERIMENTS, get_experiment
from oilspill.data import prepare_data, find_dataset_dirs, read_image_rgb, read_mask_label, colorize_labels
from oilspill.train import train_experiment
from oilspill.evaluation import evaluate_all
from oilspill.artifacts import build_summary

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory: {free/1e9:.1f} GB free / {total/1e9:.1f} GB total")
try:
    dirs = find_dataset_dirs(DATA_ROOT)
    print("Dataset directories:", {k: {kk: str(vv) for kk, vv in v.items()} for k, v in dirs.items()})
except Exception as exc:
    print("Could not locate the dataset automatically:", exc)
    print("Attach the nabilsherif/oil-spill dataset, then fix DATA_ROOT in the config cell.")
'''

PREPARE = '''# ---------------------------------------------------------------------------
# 1) Inspect the dataset, validate mask colours, build split + class weights
# ---------------------------------------------------------------------------
bundle = prepare_data(DATA_ROOT, OUTPUT_DIR, val_fraction=VAL_FRACTION, seed=SEED)
report = bundle.report

rows = []
for split in ("train", "test"):
    part = report[split]
    row = {"split": split, "images": part["num_images"], "mask_size_mismatches": part["num_mask_size_mismatches"],
           "colour_match_min": round(part["color_match_min"], 4)}
    for key in SHORT_NAMES:
        row[f"{key}_pixels"] = part["class_pixel_counts"][key]
        row[f"{key}_images"] = part["images_containing_class"][key]
    rows.append(row)
report_df = pd.DataFrame(rows).set_index("split")
display(report_df)

# Class pixel distribution (train vs test)
fractions = pd.DataFrame({
    "train": [report["train"]["class_pixel_fractions"][k] for k in SHORT_NAMES],
    "test": [report["test"]["class_pixel_fractions"][k] for k in SHORT_NAMES],
}, index=[CLASS_NAMES[i] for i in range(5)])
ax = fractions.plot.bar(figsize=(9, 4), title="Class pixel fractions (imbalance check)")
ax.set_ylabel("fraction of pixels")
plt.tight_layout()
plt.show()
print("Class weights (sqrt-inverse frequency, mean-normalised):")
print(dict(zip(SHORT_NAMES, np.round(bundle.class_weights, 3))))

# Visualise image / mask pairs before training
rng = np.random.default_rng(SEED)
indices = rng.choice(len(bundle.train_pairs), size=min(4, len(bundle.train_pairs)), replace=False)
fig, axes = plt.subplots(len(indices), 2, figsize=(14, 3.2 * len(indices)))
if len(indices) == 1:
    axes = axes[None, :]
for row_i, idx in enumerate(indices):
    pair = bundle.train_pairs[int(idx)]
    image = read_image_rgb(pair.image)
    mask, _ = read_mask_label(pair.mask)
    axes[row_i, 0].imshow(image)
    axes[row_i, 0].set_title(f"SAR image — {pair.stem}")
    axes[row_i, 1].imshow(colorize_labels(mask), vmin=0, vmax=4)
    axes[row_i, 1].set_title("Ground-truth mask")
    for ax in axes[row_i]:
        ax.axis("off")
legend = "  ".join([f"{i}={CLASS_NAMES[i]}" for i in range(5)])
fig.suptitle(legend, y=1.0)
plt.tight_layout()
plt.show()
'''

RUN = '''# ---------------------------------------------------------------------------
# 2) Train the experiments (skips finished ones; resumes partial ones)
# ---------------------------------------------------------------------------
deadline = time.time() + MAX_TOTAL_HOURS * 3600.0
for name in EXPERIMENTS_TO_RUN:
    overrides = {}
    if EPOCHS.get(name) is not None:
        overrides["epochs"] = int(EPOCHS[name])
    if BATCH_SIZES.get(name) is not None:
        overrides["batch_size"] = int(BATCH_SIZES[name])
    overrides["num_workers"] = int(NUM_WORKERS)
    remaining_h = (deadline - time.time()) / 3600.0
    if remaining_h <= 0.1:
        print(f"[{name}] skipped: no training budget left; re-run this notebook to resume/continue.")
        continue
    exp = get_experiment(name, overrides)
    print(f"\\n{'='*100}\\n[{name}] starting with budget {remaining_h:.2f} h\\n{'='*100}")
    train_experiment(exp, bundle, OUTPUT_DIR, max_hours=remaining_h, resume=True)

summary = build_summary(OUTPUT_DIR)
display(summary[[c for c in ["experiment", "status", "loss", "augmentation", "fine_tuning", "best_epoch",
                             "val_miou", "val_rare_dice", "test_miou", "test_pixel_accuracy"] if c in summary.columns]])
'''

EVALUATE = '''# ---------------------------------------------------------------------------
# 3) Final evaluation on the untouched official test split
# ---------------------------------------------------------------------------
from oilspill.evaluation import evaluate_all

completed = [
    name for name in EXPERIMENTS_TO_RUN
    if (Path(OUTPUT_DIR) / "experiments" / name / "best.pt").exists()
]
print("Evaluating:", completed)
results = evaluate_all(completed, bundle, OUTPUT_DIR)

summary = build_summary(OUTPUT_DIR)
display(summary)

# Inline training curves and qualitative examples
for name in completed:
    exp_dir = Path(OUTPUT_DIR) / "experiments" / name
    curve = exp_dir / "training_curves.png"
    if curve.exists():
        display(Markdown(f"### {name} — training history"))
        display(IPImage(filename=str(curve)))
    qualitative = sorted((exp_dir / "qualitative").glob("*.png"))[:3] if (exp_dir / "qualitative").exists() else []
    for image_path in qualitative:
        display(IPImage(filename=str(image_path)))
'''

ZIP = '''# ---------------------------------------------------------------------------
# 4) Package the artifacts for download (everything except resumable last.pt)
# ---------------------------------------------------------------------------
archive = Path("/kaggle/working/oilspill_artifacts.zip")
if archive.exists():
    archive.unlink()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(Path(OUTPUT_DIR).rglob("*")):
        if not path.is_file():
            continue
        if path.name == "last.pt" or path.name.endswith(".tmp"):
            continue
        zf.write(path, arcname=str(Path("oilspill_runs") / path.relative_to(OUTPUT_DIR)))
print(f"Archive: {archive} ({archive.stat().st_size/1e6:.1f} MB)")

print("\\nArtifacts in", OUTPUT_DIR)
for path in sorted(Path(OUTPUT_DIR).iterdir()):
    print(" -", path.name)
print("\\nDownload `oilspill_artifacts.zip` from the notebook output, then run local/analyze_results.py on it.")
'''

FOOTER = """## After the run

- Download **`oilspill_artifacts.zip`** from the notebook output panel.
- Extract it locally and run `python local/analyze_results.py --runs <extracted folder>`
  to regenerate training curves, confusion matrices, per-class tables and the
  failure-analysis CSV from the saved predictions.
- The saved `best.pt` checkpoints are plain PyTorch `state_dict`s, so the
  models can be re-loaded for further analysis without Kaggle.
- If Kaggle stopped the session early, simply re-run the notebook: finished
  experiments are skipped and unfinished ones resume from the last epoch
  checkpoint. Do **not** tune anything on the test set; use validation results
  for all model selection.
"""

cells = [
    markdown(HEADER),
    code(CONFIG),
    code("!mkdir -p /kaggle/working/oilspill\n"),
]

for module in MODULES:
    source = (PACKAGE / module).read_text(encoding="utf-8").replace("\r\n", "\n")
    cells.append(code(f"%%writefile /kaggle/working/oilspill/{module}\n" + source))

cells += [
    code(SETUP),
    markdown("## 1) Dataset inspection and preprocessing\n"),
    code(PREPARE),
    markdown("## 2) Training — at least two documented approaches per model\n"),
    code(RUN),
    markdown("## 3) Final evaluation on the official test split\n"),
    code(EVALUATE),
    markdown("## 4) Export artifacts\n"),
    code(ZIP),
    markdown(FOOTER),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB, {len(cells)} cells)")
