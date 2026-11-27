"""Full-resolution sliding-window inference and evaluation helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import CLASS_NAMES, NUM_CLASSES, PALETTE, SHORT_NAMES, save_json
from .data import DataBundle, OilSpillDataset, colorize_labels, read_image_rgb, read_mask_label
from .metrics import add_loss, confusion_from_pixels, metrics_from_confusion, per_image_metrics, per_image_table, plot_confusion


def _positions(total: int, tile: int, stride: int) -> List[int]:
    if total <= tile:
        return [0]
    positions = list(range(0, total - tile + 1, max(1, stride)))
    if positions[-1] != total - tile:
        positions.append(total - tile)
    return sorted(set(positions))


def _progress(iterable, desc: str = ""):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, desc=desc)
    except Exception:
        return iterable


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, enabled=bool(enabled and device.type == "cuda"))


@torch.inference_mode()
def sliding_predict(
    model: torch.nn.Module,
    image: torch.Tensor,
    num_classes: int,
    tile_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    amp: bool = True,
    criterion: Optional[torch.nn.Module] = None,
    target: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[float]]:
    """Predict a full-resolution label map by averaging overlapping tiles.

    `image` is a CHW float tensor (already normalised); `target` is an optional
    HxW integer mask.  When `criterion` and `target` are given, the tile-level
    validation loss is returned as well (overlaps are included; it is a
    monitoring signal, not a re-weighted full-image loss).
    """
    if image.ndim != 3:
        raise ValueError(f"Expected CHW image, got {tuple(image.shape)}")
    _, height, width = image.shape
    tile = int(tile_size)
    if tile % 16 != 0:
        raise ValueError("tile_size must be divisible by 16")
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h or pad_w:
        image = F.pad(image.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
    padded_h, padded_w = image.shape[-2:]
    if target is not None and (pad_h or pad_w):
        target_padded = np.pad(target, ((0, pad_h), (0, pad_w)), mode="edge")
    else:
        target_padded = target

    ys = _positions(padded_h, tile, stride)
    xs = _positions(padded_w, tile, stride)
    coords = [(y, x) for y in ys for x in xs]

    logits_sum = torch.zeros((num_classes, padded_h, padded_w), dtype=torch.float32, device=device)
    counts = torch.zeros((1, padded_h, padded_w), dtype=torch.float32, device=device)
    loss_sum = 0.0
    loss_pixels = 0

    for start in range(0, len(coords), max(1, batch_size)):
        chunk = coords[start : start + max(1, batch_size)]
        batch = torch.stack([image[:, y : y + tile, x : x + tile] for y, x in chunk]).to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(batch)
        logits = logits.float()
        if logits.shape[-2:] != (tile, tile):
            logits = F.interpolate(logits, size=(tile, tile), mode="bilinear", align_corners=False)
        if criterion is not None and target_padded is not None:
            # The loss is accumulated tile-by-tile below so each tile uses its own target.
            for k, (y, x) in enumerate(chunk):
                t_k = torch.from_numpy(np.ascontiguousarray(target_padded[y : y + tile, x : x + tile])).long().to(device)
                loss_sum += float(criterion(logits[k : k + 1], t_k.unsqueeze(0)).item()) * t_k.numel()
                loss_pixels += int(t_k.numel())
        for k, (y, x) in enumerate(chunk):
            logits_sum[:, y : y + tile, x : x + tile] += logits[k]
            counts[:, y : y + tile, x : x + tile] += 1.0

    merged = logits_sum / counts.clamp_min(1.0)
    merged = merged[:, :height, :width]
    pred = merged.argmax(dim=0).detach().cpu().numpy().astype(np.uint8)
    loss = (loss_sum / loss_pixels) if loss_pixels > 0 else None
    return pred, loss


def evaluate_dataset(
    model: torch.nn.Module,
    dataset: OilSpillDataset,
    cfg: Dict[str, Any],
    device: torch.device,
    criterion: Optional[torch.nn.Module] = None,
    compute_per_image: bool = False,
    desc: str = "eval",
) -> Tuple[Dict[str, Any], np.ndarray, List[Dict[str, Any]]]:
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    losses: List[float] = []
    rows: List[Dict[str, Any]] = []
    for i in _progress(range(len(dataset)), desc=desc):
        sample = dataset[i]
        target = sample["mask"].numpy()
        pred, loss = sliding_predict(
            model,
            sample["image"],
            num_classes=NUM_CLASSES,
            tile_size=int(cfg["tile_size"]),
            stride=int(cfg["tile_stride"]),
            batch_size=int(cfg["val_batch_size"]),
            device=device,
            amp=bool(cfg.get("amp", True)),
            criterion=criterion,
            target=target,
        )
        cm += confusion_from_pixels(pred, target)
        if loss is not None:
            losses.append(float(loss))
        if compute_per_image:
            rows.append(per_image_metrics(pred, target, sample["name"], loss))
    metrics = metrics_from_confusion(cm)
    metrics = add_loss(metrics, float(np.mean(losses)) if losses else None)
    return metrics, cm, rows


# ---------------------------------------------------------------------------
# Test-set evaluation with saved predictions, confusion matrix and figures
# ---------------------------------------------------------------------------
def save_label_png(labels: np.ndarray, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(labels.astype(np.uint8), mode="L").save(path)


def save_color_png(labels: np.ndarray, path: Path, palette: np.ndarray = PALETTE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colorize_labels(labels, palette), mode="RGB").save(path)


def select_qualitative(rows: Sequence[Dict[str, Any]], max_items: int = 8) -> List[Tuple[str, str]]:
    def with_key(key):
        return [r for r in rows if r.get(key) is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]

    chosen: List[Tuple[str, str]] = []

    def add(candidates, reason, n=1):
        for row in candidates[:n]:
            if all(row["name"] != name for name, _ in chosen):
                chosen.append((row["name"], reason))

    add(sorted(with_key("dice_oil"), key=lambda r: r["dice_oil"]), "worst oil-spill Dice", 2)
    add(sorted(with_key("dice_oil"), key=lambda r: r["dice_oil"], reverse=True), "best oil-spill Dice", 1)
    add(sorted(with_key("dice_lookalike"), key=lambda r: r["dice_lookalike"]), "worst look-alike Dice", 1)
    ship_rows = [r for r in with_key("dice_ships") if r.get("gt_pixels_ships", 0) > 0]
    add(sorted(ship_rows, key=lambda r: r["dice_ships"]), "missed/small ships", 1)
    add(sorted(with_key("miou"), key=lambda r: r["miou"]), "worst overall mIoU", 1)
    add(sorted(with_key("miou"), key=lambda r: r["miou"], reverse=True), "best overall mIoU", 1)
    median = sorted(with_key("miou"), key=lambda r: r["miou"])
    if median:
        add([median[len(median) // 2]], "median example", 1)
    return chosen[:max_items]


def make_qualitative_grid(
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
    path: Path,
    palette: np.ndarray = PALETTE,
) -> None:
    gray = image.astype(np.float32).mean(axis=2)
    lo, hi = np.percentile(gray, [2, 98])
    if hi <= lo:
        lo, hi = 0, 255
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    axes[0].imshow(gray, cmap="gray", vmin=lo, vmax=hi)
    axes[0].set_title("SAR input")
    axes[1].imshow(colorize_labels(gt, palette))
    axes[1].set_title("Ground truth")
    axes[2].imshow(colorize_labels(pred, palette))
    axes[2].set_title("Prediction")
    errors = pred.astype(np.int64) != gt.astype(np.int64)
    axes[3].imshow(gray, cmap="gray", vmin=lo, vmax=hi)
    overlay = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.float32)
    overlay[errors] = [1.0, 0.0, 0.0, 0.65]
    axes[3].imshow(overlay)
    axes[3].set_title(f"Errors (red, {errors.mean():.2%} pixels)")
    for ax in axes:
        ax.axis("off")
    legend = "  ".join([f"{i}:{CLASS_NAMES[i]}" for i in range(NUM_CLASSES)])
    fig.suptitle(f"{title}\n{legend}", fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_test_and_save(
    model: torch.nn.Module,
    dataset: OilSpillDataset,
    cfg: Dict[str, Any],
    exp_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    criterion: Optional[torch.nn.Module] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run the untouched official test split once and save every artifact."""
    exp_dir = Path(exp_dir)
    output_dir = Path(output_dir)
    pred_dir = exp_dir / "predictions_test"
    pred_color_dir = exp_dir / "predictions_test_color"
    gt_dir = output_dir / "test_gt"
    gt_color_dir = output_dir / "test_gt_color"
    for folder in (pred_dir, pred_color_dir, gt_dir, gt_color_dir):
        folder.mkdir(parents=True, exist_ok=True)

    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    losses: List[float] = []
    rows: List[Dict[str, Any]] = []
    preds: Dict[str, np.ndarray] = {}
    gts: Dict[str, np.ndarray] = {}

    for i in _progress(range(len(dataset)), desc=f"test {exp_dir.name}"):
        sample = dataset[i]
        target = sample["mask"].numpy()
        pred, loss = sliding_predict(
            model,
            sample["image"],
            num_classes=NUM_CLASSES,
            tile_size=int(cfg["tile_size"]),
            stride=int(cfg["tile_stride"]),
            batch_size=int(cfg["val_batch_size"]),
            device=device,
            amp=bool(cfg.get("amp", True)),
            criterion=criterion,
            target=target,
        )
        name = sample["name"]
        cm += confusion_from_pixels(pred, target)
        if loss is not None:
            losses.append(float(loss))
        rows.append(per_image_metrics(pred, target, name, loss))
        preds[name] = pred
        gts[name] = target
        save_label_png(pred, pred_dir / f"{name}.png")
        save_color_png(pred, pred_color_dir / f"{name}.png")
        save_label_png(target, gt_dir / f"{name}.png")
        save_color_png(target, gt_color_dir / f"{name}.png")

    metrics = add_loss(metrics_from_confusion(cm), float(np.mean(losses)) if losses else None)
    save_json(exp_dir / "metrics_test.json", metrics)
    per_image_table(rows, exp_dir / "per_image_test.csv")
    plot_confusion(cm, exp_dir / "confusion_test.png", title=f"{exp_dir.name} - official test")

    qdir = exp_dir / "qualitative"
    qdir.mkdir(parents=True, exist_ok=True)
    pair_by_name = {p.stem: p for p in dataset.pairs}
    row_by_name = {r["name"]: r for r in rows}
    index_rows = []
    for name, reason in select_qualitative(rows):
        pair = pair_by_name.get(name)
        if pair is None:
            continue
        row = row_by_name[name]
        title = (
            f"{name} | {reason} | mIoU={row['miou']:.3f} "
            f"oil Dice={row['dice_oil'] if row['dice_oil'] is not None else float('nan'):.3f} "
            f"ship Dice={row['dice_ships'] if row['dice_ships'] is not None else float('nan'):.3f}"
        )
        make_qualitative_grid(
            read_image_rgb(pair.image),
            gts[name],
            preds[name],
            title,
            qdir / f"{name}.png",
        )
        index_rows.append(
            {
                "name": name,
                "reason": reason,
                "miou": row["miou"],
                "dice_oil": row["dice_oil"],
                "dice_lookalike": row["dice_lookalike"],
                "dice_ships": row["dice_ships"],
            }
        )
    if index_rows:
        import pandas as pd

        pd.DataFrame(index_rows).to_csv(qdir / "index.csv", index=False)

    return metrics, rows
