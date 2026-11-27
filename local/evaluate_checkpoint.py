"""Evaluate a downloaded Kaggle checkpoint against a local copy of the dataset.

This is an offline sanity check / re-evaluation helper.  It rebuilds the model
from the experiment definition (no ImageNet download needed), loads ``best.pt``
and runs the same full-resolution sliding-window evaluation as on Kaggle.

Examples
--------
    # Official test split, CPU or GPU chosen automatically
    python local/evaluate_checkpoint.py ^
        --checkpoint path/to/oilspill_runs/experiments/unet_ce_dice/best.pt ^
        --experiment unet_ce_dice --data-root path/to/oil-spill

    # Quick CPU run with smaller tiles (must be divisible by 16)
    python local/evaluate_checkpoint.py ... --device cpu --tile-size 256 --tile-stride 192 --batch-size 4

The script writes predictions, a confusion matrix, per-image metrics and
qualitative panels to ``--output-dir`` (default: ``local_eval/<experiment>``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))

from oilspill.config import (  # noqa: E402
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SHORT_NAMES,
    get_experiment,
    load_json,
    safe_torch_load,
)
from oilspill.data import OilSpillDataset, find_dataset_dirs, pair_files, read_image_rgb  # noqa: E402
from oilspill.inference import evaluate_test_and_save  # noqa: E402
from oilspill.models import build_model  # noqa: E402


def find_image_stats(checkpoint: Path) -> Optional[Dict[str, Any]]:
    """Look for image_stats.json in the run directory above the checkpoint."""
    for parent in [checkpoint.parent, *checkpoint.parents]:
        candidate = parent / "image_stats.json"
        if candidate.exists():
            return load_json(candidate, None)
    return None


def dataset_mean_std(images_dir: Path, max_images: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic fallback if image_stats.json was not downloaded."""
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    if len(files) > max_images:
        step = max(1, len(files) // max_images)
        files = files[::step][:max_images]
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    pixels = 0
    for path in files:
        img = read_image_rgb(path).astype(np.float64) / 255.0
        flat = img.reshape(-1, 3)
        total += flat.sum(axis=0)
        total_sq += (flat**2).sum(axis=0)
        pixels += flat.shape[0]
    mean = total / max(1, pixels)
    var = total_sq / max(1, pixels) - mean**2
    return mean.astype(np.float32), np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Downloaded best.pt / last.pt")
    parser.add_argument("--experiment", required=True, help="Experiment name used during training, e.g. unet_ce_dice")
    parser.add_argument("--data-root", required=True, type=Path, help="Dataset root (the folder containing oil-spill/)")
    parser.add_argument("--output-dir", default=None, type=Path, help="Default: local_eval/<experiment>")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--tile-size", type=int, default=None, help="Override experiment tile size (multiple of 16)")
    parser.add_argument("--tile-stride", type=int, default=None, help="Override experiment tile stride")
    parser.add_argument("--batch-size", type=int, default=None, help="Tiles per forward pass")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP even on CUDA")
    parser.add_argument("--max-images", type=int, default=None, help="Evaluate only the first N test images (debug)")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    exp = get_experiment(args.experiment)
    if args.tile_size is not None:
        exp["tile_size"] = args.tile_size
    if args.tile_stride is not None:
        exp["tile_stride"] = args.tile_stride
    if args.batch_size is not None:
        exp["val_batch_size"] = args.batch_size
    if args.no_amp:
        exp["amp"] = False
    if int(exp["tile_size"]) % 16 != 0:
        raise ValueError("--tile-size must be divisible by 16")

    out_dir = args.output_dir or (ROOT / "local_eval" / args.experiment)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- model -----------------------------------------------------------
    ckpt = safe_torch_load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model = build_model(exp, pretrained=False)
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[eval] loaded {args.checkpoint} (epoch {ckpt.get('epoch') if isinstance(ckpt, dict) else '?'})")
    print(f"[eval] device={device} tile={exp['tile_size']} stride={exp['tile_stride']} batch={exp['val_batch_size']}")

    # ---- data ------------------------------------------------------------
    dirs = find_dataset_dirs(args.data_root)
    test_pairs = pair_files(dirs["test"]["images"], dirs["test"]["masks"])
    if args.max_images:
        test_pairs = test_pairs[: args.max_images]
    print(f"[eval] test images: {len(test_pairs)} from {dirs['test']['images']}")

    stats = find_image_stats(args.checkpoint)
    if exp["normalization"] == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif stats and "mean_rgb_01" in stats:
        mean = np.asarray(stats["mean_rgb_01"], dtype=np.float32)
        std = np.asarray(stats["std_rgb_01"], dtype=np.float32)
        print(f"[eval] using training image_stats.json: mean={np.round(mean, 3).tolist()} std={np.round(std, 3).tolist()}")
    else:
        print("[warn] image_stats.json not found next to the checkpoint; estimating mean/std from test images. "
              "For exact reproduction download image_stats.json from the Kaggle run.")
        mean, std = dataset_mean_std(dirs["test"]["images"])

    test_ds = OilSpillDataset(test_pairs, train=False, mean=mean, std=std, samples_per_epoch=1, cache_items=0)

    # ---- evaluate --------------------------------------------------------
    metrics, rows = evaluate_test_and_save(
        model,
        test_ds,
        exp,
        out_dir,
        out_dir,
        device,
        criterion=None,  # loss is not required for the report and avoids needing class weights
    )

    print("\n=== Overall test metrics ===")
    print(f"mIoU               : {metrics['miou']:.4f}")
    print(f"pixel accuracy     : {metrics['pixel_accuracy']:.4f}")
    dice_values = [v for v in metrics["dice"].values() if v is not None]
    print(f"mean Dice          : {np.mean(dice_values):.4f}")
    print(f"rare-class Dice    : {metrics['rare_dice']:.4f}")
    print("\n=== Per class ===")
    print(f"{'class':<14}{'IoU':>8}{'Dice':>8}{'precision':>11}{'recall':>8}{'GT px':>12}")
    for i, key in enumerate(SHORT_NAMES):
        iou = metrics["iou"].get(key)
        dice = metrics["dice"].get(key)
        precision = metrics["precision"].get(key)
        recall = metrics["recall"].get(key)
        gt_pixels = metrics["gt_pixels"].get(key, 0)
        fmt = lambda v: f"{v:8.4f}" if isinstance(v, (int, float)) and not np.isnan(v) else f"{'n/a':>8}"
        print(f"{CLASS_NAMES[i]:<14}{fmt(iou)}{fmt(dice)}{fmt(precision)}{fmt(recall)}{gt_pixels:>12}")
    print(f"\nArtifacts written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
