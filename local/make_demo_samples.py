"""Build built-in demo samples for the GUI.

The Kaggle artifacts contain qualitative panels (SAR input | ground truth |
prediction | errors) but not the raw test images.  Each panel's *first*
subplot is the real test scene, so we crop it out of the figure at native
panel resolution, pair it with the matching full-resolution ground-truth
label mask (rescaled to the same size) and write a small manifest the GUI
can read.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "oilspill_runs"
OUT = ROOT / "demo_samples"
TEST_GT = RUNS / "test_gt"
PREFERRED = "deeplab_full_focal_dice"
# Hand-picked mix: best / median / rare-class / failure scenes.
CURATED = [
    "img_0025",  # best oil-spill Dice
    "img_0008",  # best oil-spill Dice
    "img_0001",  # median example
    "img_0013",  # median example
    "img_0033",  # median example
    "img_0005",  # missed/small ships
    "img_0016",  # missed/small ships
    "img_0053",  # worst overall mIoU
    "img_0002",  # worst oil-spill Dice
]


def panel_image_rect(arr: np.ndarray) -> Tuple[int, int, int, int]:
    """Locate the four-side-by-side image band in a qualitative figure panel."""
    rgb = arr[..., :3].astype(np.int16)
    ink = (rgb < 250).any(axis=2)

    col_sums = ink.sum(axis=0)
    if col_sums.max() == 0:
        raise ValueError("empty figure")
    cols = np.flatnonzero(col_sums > 0.4 * col_sums.max())
    # Group contiguous column runs; the first run is the leftmost subplot.
    runs: List[Tuple[int, int]] = []
    start = prev = int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c != prev + 1:
            runs.append((start, prev))
            start = c
        prev = c
    runs.append((start, prev))
    x0, x1 = runs[0]
    width = x1 - x0 + 1

    band = ink[:, x0 : x1 + 1]
    row_sums = band.sum(axis=1)
    rows = np.flatnonzero(row_sums > 0.5 * width)
    if rows.size == 0:
        raise ValueError("could not find image band")
    y0, y1 = int(rows[0]), int(rows[-1])
    return x0, y0, x1 + 1, y1 + 1


def collect_panels() -> Dict[str, Tuple[Path, Optional[dict]]]:
    """Union of qualitative panels across experiments, preferring the best model."""
    chosen: Dict[str, Tuple[Path, Optional[dict]]] = {}

    def read_index(exp_dir: Path) -> Dict[str, dict]:
        index = exp_dir / "qualitative" / "index.csv"
        if not index.exists():
            return {}
        with open(index, "r", encoding="utf-8", newline="") as fh:
            return {row["name"]: row for row in csv.DictReader(fh)}

    order = [PREFERRED] + [p.name for p in sorted((RUNS / "experiments").iterdir()) if p.name != PREFERRED]
    for exp_name in order:
        exp_dir = RUNS / "experiments" / exp_name
        qdir = exp_dir / "qualitative"
        if not qdir.exists():
            continue
        rows = read_index(exp_dir)
        for png in sorted(qdir.glob("*.png")):
            if png.stem not in chosen:
                chosen[png.stem] = (png, rows.get(png.stem))
    return chosen


def pretty_note(row: Optional[dict]) -> str:
    if not row:
        return ""
    reason = (row.get("reason") or "").strip()
    bits = []
    if row.get("miou"):
        bits.append(f"mIoU {float(row['miou']):.3f}")
    for key, label in (("dice_oil", "oil"), ("dice_lookalike", "look-alike"), ("dice_ships", "ships")):
        val = row.get(key)
        if val not in (None, ""):
            bits.append(f"{label} Dice {float(val):.3f}")
    detail = " · ".join(bits)
    if reason and detail:
        return f"{reason} ({detail})"
    return reason or detail


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in list(OUT.glob("*.png")) + list(OUT.glob("manifest.json")):
        stale.unlink()
    panels = collect_panels()
    if not panels:
        raise SystemExit("No qualitative panels found")

    ordered = [(n, panels[n]) for n in CURATED if n in panels]
    entries: List[dict] = []
    for name, (png, row) in ordered:
        gt_path = TEST_GT / f"{name}.png"
        if not gt_path.exists():
            continue
        arr = np.array(Image.open(png).convert("RGBA"))
        x0, y0, x1, y1 = panel_image_rect(arr)
        crop = arr[y0:y1, x0:x1, :3]
        if crop.size == 0:
            continue

        image = Image.fromarray(crop.astype(np.uint8), mode="RGB")
        gt = Image.open(gt_path)
        gt = gt.resize(image.size, Image.NEAREST)

        img_out = OUT / f"{name}.png"
        mask_out = OUT / f"{name}_mask.png"
        image.save(img_out)
        gt.save(mask_out)

        entries.append(
            {
                "id": name,
                "image": img_out.name,
                "mask": mask_out.name,
                "note": pretty_note(row),
            }
        )
        print(f"{name}: {image.size[0]}x{image.size[1]} from {png.parent.parent.name}")

    manifest = {"samples": entries}
    with open(OUT / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nWrote {len(entries)} samples to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
