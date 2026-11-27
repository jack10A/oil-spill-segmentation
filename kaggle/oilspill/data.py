"""Dataset discovery, mask validation/decoding, split creation and augmentation."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import (
    CLASS_NAMES,
    MASK_MIN_COLOR_MATCH,
    NUM_CLASSES,
    PALETTE,
    SHORT_NAMES,
    load_json,
    save_json,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_DIR_NAMES = ("labels", "masks", "label", "mask", "annotations", "gt")
IMAGE_DIR_NAMES = ("images", "image", "imgs", "img")


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path
    stem: str


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def _first_existing(base: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        for candidate in (base / name, base / name.capitalize(), base / name.upper()):
            if candidate.is_dir():
                return candidate
    return None


def find_dataset_dirs(data_root: str | Path) -> Dict[str, Dict[str, Path]]:
    """Find train/test image and mask directories robustly.

    Supports both `/kaggle/input/oil-spill/oil-spill/train/images` and the
    flatter `/kaggle/input/oil-spill/train/images` layout.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    candidates: List[Path] = [root]
    # Common one- and two-level nested dataset folders.
    for depth in range(2):
        for child in sorted(root.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                candidates.append(child)
    for child in list(candidates):
        for grandchild in sorted(child.iterdir()) if child.is_dir() else []:
            if grandchild.is_dir() and not grandchild.name.startswith("."):
                candidates.append(grandchild)
    # De-duplicate, preserve order.
    seen = set()
    unique_candidates = []
    for c in candidates:
        key = str(c.resolve())
        if key not in seen:
            seen.add(key)
            unique_candidates.append(c)

    result: Dict[str, Dict[str, Path]] = {}
    for split in ("train", "test"):
        found = None
        for base in unique_candidates:
            split_dir = base / split
            if not split_dir.is_dir():
                # Some exports use Train/Test or train_set.
                alt = [p for p in base.iterdir() if p.is_dir() and p.name.lower().startswith(split)]
                split_dir = alt[0] if alt else None
            if split_dir is None or not split_dir.is_dir():
                continue
            img_dir = _first_existing(split_dir, IMAGE_DIR_NAMES)
            mask_dir = _first_existing(split_dir, MASK_DIR_NAMES)
            if img_dir is not None and mask_dir is not None:
                found = {"images": img_dir, "masks": mask_dir}
                break
        if found is None:
            raise FileNotFoundError(
                f"Could not find {split}/images and {split}/labels (or masks) under {root}. "
                f"Expected e.g. {root}/oil-spill/train/images. Set DATA_ROOT explicitly."
            )
        result[split] = found
    return result


def _clean_stem(stem: str) -> str:
    stem = stem.lower()
    stem = re.sub(r"(?:_|-)?(?:mask|label|labels|gt|groundtruth|annotation)$", "", stem)
    return stem


def pair_files(image_dir: Path, mask_dir: Path) -> List[Pair]:
    images = sorted(p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    masks = sorted(p for p in Path(mask_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images or not masks:
        raise FileNotFoundError(f"No images/masks found in {image_dir} / {mask_dir}")

    exact = {p.stem: p for p in masks}
    cleaned = {}
    for mask in masks:
        cleaned.setdefault(_clean_stem(mask.stem), []).append(mask)

    pairs: List[Pair] = []
    missing: List[str] = []
    for image in images:
        mask = exact.get(image.stem)
        if mask is None:
            options = cleaned.get(_clean_stem(image.stem), [])
            mask = options[0] if len(options) == 1 else None
        if mask is None:
            missing.append(image.name)
        else:
            pairs.append(Pair(image=image, mask=mask, stem=image.stem))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} image(s) have no uniquely matching mask, e.g. {missing[:5]}. "
            f"Image dir: {image_dir}; mask dir: {mask_dir}"
        )
    if len(pairs) != len(images):
        raise RuntimeError("Internal pairing error")
    if len(masks) != len(images):
        print(f"[data] warning: {len(images)} images but {len(masks)} masks; using matched pairs")
    return pairs


# ---------------------------------------------------------------------------
# Image and mask reading
# ---------------------------------------------------------------------------
def _to_uint8(arr: np.ndarray, name: str = "") -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    original_dtype = arr.dtype
    arr = arr.astype(np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[finite], [1.0, 99.0])
    if hi <= lo:
        hi = float(arr[finite].max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = (arr - lo) / (hi - lo)
    print(f"[data] warning: {name or 'image'} was {original_dtype}; applied 1-99% percentile stretch")
    return (np.clip(arr, 0, 1) * 255).astype(np.uint8)


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (H, W, 3)."""
    with Image.open(path) as im:
        if im.mode in ("P", "PA"):
            im = im.convert("RGB")
        arr = np.array(im)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported image shape {arr.shape} for {path}")
    return _to_uint8(arr, Path(path).name)


def read_mask_label(
    path: str | Path,
    palette: np.ndarray = PALETTE,
    min_match: float = 0.0,
    strict: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode an RGB (or integer) mask to a single-channel class map.

    Returns (labels, info).  RGB pixels are matched exactly against the official
    palette; unmatched anti-aliased pixels are assigned to the nearest palette
    colour only after the exact match fraction has been measured.  If the exact
    match fraction is below `min_match` the mask palette is probably wrong and
    an informative error is raised.
    """
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("P", "PA"):
            arr = np.array(im.convert("RGB"))
        else:
            arr = np.array(im)
    palette = np.asarray(palette, dtype=np.int16)
    info: Dict[str, Any] = {"mode": mode, "path": str(path)}

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]

    if arr.ndim == 2:
        if arr.dtype.kind not in "iu":
            raise ValueError(f"Unsupported 2-D mask dtype {arr.dtype} for {path}")
        if arr.min() >= 0 and arr.max() < NUM_CLASSES:
            labels = arr.astype(np.int64)
            info.update({"kind": "index", "matched_fraction": 1.0, "unique_colors": int(np.unique(arr).size)})
            return labels, info
        raise ValueError(
            f"2-D mask {path} has values {arr.min()}..{arr.max()}, not class IDs 0..4. "
            "Expected the RGB colour masks or an integer label mask."
        )

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported mask shape {arr.shape} for {path}")

    rgb = arr.astype(np.int16)
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2].astype(np.int32)
    pal_packed = (palette[:, 0].astype(np.int32) << 16) | (palette[:, 1].astype(np.int32) << 8) | palette[:, 2].astype(np.int32)
    exact_lookup = {int(c): i for i, c in enumerate(pal_packed)}

    uniq, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    labels_uniq = np.full(len(uniq), -1, dtype=np.int16)
    unmatched_idx = []
    for i, colour in enumerate(uniq):
        label = exact_lookup.get(int(colour))
        if label is None:
            unmatched_idx.append(i)
        else:
            labels_uniq[i] = label

    matched_pixels = int(counts[labels_uniq >= 0].sum())
    total = int(counts.sum())
    matched_fraction = matched_pixels / max(1, total)

    if unmatched_idx:
        uniq_rgb = np.stack(
            [((uniq[unmatched_idx] >> 16) & 255), ((uniq[unmatched_idx] >> 8) & 255), (uniq[unmatched_idx] & 255)],
            axis=1,
        ).astype(np.int32)
        dist = ((uniq_rgb[:, None, :] - palette[None, :, :].astype(np.int32)) ** 2).sum(axis=2)
        labels_uniq[unmatched_idx] = dist.argmin(axis=1)

    if matched_fraction < min_match or (strict and matched_fraction < 1.0):
        top = []
        if unmatched_idx:
            order = np.argsort(-counts[unmatched_idx])[:5]
            for k in order:
                i = unmatched_idx[k]
                top.append(
                    {
                        "rgb": [int((uniq[i] >> 16) & 255), int((uniq[i] >> 8) & 255), int(uniq[i] & 255)],
                        "pixels": int(counts[i]),
                    }
                )
        raise ValueError(
            f"Mask {path} only matches the expected palette for {matched_fraction:.2%} of pixels. "
            f"Top unmatched colours: {top}. Verify PALETTE / preprocess the masks before training."
        )

    labels = labels_uniq[inverse].reshape(arr.shape[:2])
    info.update(
        {
            "kind": "rgb",
            "matched_fraction": float(matched_fraction),
            "unique_colors": int(len(uniq)),
            "unmatched_colors": int(len(unmatched_idx)),
        }
    )
    return labels.astype(np.int64), info


# ---------------------------------------------------------------------------
# Full dataset scan / report
# ---------------------------------------------------------------------------
def _progress(iterable, desc: str):
    try:
        from tqdm.auto import tqdm

        return tqdm(iterable, desc=desc)
    except Exception:
        return iterable


def scan_split(
    pairs: Sequence[Pair],
    split: str,
    palette: np.ndarray = PALETTE,
    sample_images: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    presence_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    presence: Dict[str, int] = {}
    sizes: List[Tuple[int, int]] = []
    mask_modes = Counter()
    mismatches: List[Dict[str, Any]] = []
    match_values: List[float] = []
    worst_matches: List[Dict[str, Any]] = []

    for pair in _progress(pairs, f"scan {split}"):
        with Image.open(pair.image) as im:
            width, height = im.size
        labels, info = read_mask_label(pair.mask, palette=palette, min_match=0.0)
        mask_modes.update([info.get("mode", "?")])
        mh, mw = labels.shape
        if (mw, mh) != (width, height):
            mismatches.append({"name": pair.stem, "image": [width, height], "mask": [mw, mh]})
            labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        sizes.append((width, height))
        counts += np.bincount(labels.reshape(-1), minlength=NUM_CLASSES).astype(np.int64)
        present = np.bincount(labels.reshape(-1), minlength=NUM_CLASSES) > 0
        presence_counts += present.astype(np.int64)
        bits = 0
        for c in range(NUM_CLASSES):
            if present[c]:
                bits |= 1 << c
        presence[pair.stem] = bits
        mf = float(info.get("matched_fraction", 1.0))
        match_values.append(mf)
        if mf < 0.999:
            worst_matches.append({"name": pair.stem, "matched_fraction": mf, **{k: info.get(k) for k in ("mode", "unique_colors", "unmatched_colors")}})

    # Dataset mean/std from a deterministic sample of training images.
    mean = None
    std = None
    sampled = 0
    if split == "train" and len(pairs) > 0:
        rng = np.random.default_rng(seed)
        n = min(sample_images, len(pairs))
        indices = rng.choice(len(pairs), size=n, replace=False)
        sums = np.zeros(3, dtype=np.float64)
        sumsq = np.zeros(3, dtype=np.float64)
        pixels = 0
        for i in indices:
            img = read_image_rgb(pairs[int(i)].image).astype(np.float64) / 255.0
            flat = img.reshape(-1, 3)
            sums += flat.sum(axis=0)
            sumsq += (flat**2).sum(axis=0)
            pixels += flat.shape[0]
        mean = (sums / max(1, pixels)).tolist()
        var = sumsq / max(1, pixels) - (sums / max(1, pixels)) ** 2
        std = np.sqrt(np.maximum(var, 1e-8)).tolist()
        sampled = n

    worst_matches = sorted(worst_matches, key=lambda x: x["matched_fraction"])[:10]
    size_counts = Counter(sizes)
    report = {
        "split": split,
        "num_images": len(pairs),
        "image_sizes": [{"width": w, "height": h, "count": c} for (w, h), c in size_counts.most_common(10)],
        "mask_modes": dict(mask_modes),
        "mask_size_mismatches": mismatches[:20],
        "num_mask_size_mismatches": len(mismatches),
        "class_pixel_counts": {SHORT_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)},
        "class_pixel_fractions": {SHORT_NAMES[i]: float(counts[i] / max(1, counts.sum())) for i in range(NUM_CLASSES)},
        "images_containing_class": {SHORT_NAMES[i]: int(presence_counts[i]) for i in range(NUM_CLASSES)},
        "color_match_min": float(min(match_values)) if match_values else 1.0,
        "color_match_mean": float(np.mean(match_values)) if match_values else 1.0,
        "worst_color_matches": worst_matches,
        "image_stats_sample": sampled,
        "mean_rgb_01": mean,
        "std_rgb_01": std,
        "presence": presence,
    }
    return report


# ---------------------------------------------------------------------------
# Reproducible split and class weights
# ---------------------------------------------------------------------------
def make_split(
    pairs: Sequence[Pair],
    presence: Dict[str, int],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Pair], List[Pair], Dict[str, int]]:
    """Stratify by the rarest class present in each image.

    This keeps oil spills, look-alikes and ships represented in both sets even
    though they occupy very few pixels.  The official test set is never used.
    """
    presence_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for bits in presence.values():
        for c in range(NUM_CLASSES):
            if bits & (1 << c):
                presence_counts[c] += 1
    groups: Dict[int, List[Pair]] = {}
    for pair in pairs:
        bits = presence.get(pair.stem, 0)
        present = [c for c in range(1, NUM_CLASSES) if bits & (1 << c)]
        primary = min(present, key=lambda c: (presence_counts[c], c)) if present else 0
        groups.setdefault(primary, []).append(pair)

    rng = random.Random(int(seed))
    train: List[Pair] = []
    val: List[Pair] = []
    for cls in sorted(groups):
        items = list(groups[cls])
        rng.shuffle(items)
        if len(items) >= 5:
            n_val = max(1, int(round(len(items) * val_fraction)))
        elif len(items) >= 2 and cls in (1, 2, 3):
            n_val = 1
        else:
            n_val = 0
        n_val = min(n_val, len(items) - 1)
        val.extend(items[:n_val])
        train.extend(items[n_val:])

    def val_has(cls: int) -> bool:
        return any(presence.get(p.stem, 0) & (1 << cls) for p in val)

    # Guarantee that rare classes seen at least twice appear in validation.
    for cls in (1, 2, 3, 4):
        if presence_counts[cls] >= 2 and not val_has(cls):
            for i, pair in enumerate(train):
                if presence.get(pair.stem, 0) & (1 << cls):
                    val.append(train.pop(i))
                    break

    if not train or not val:
        raise RuntimeError("Split creation produced an empty train or validation set")

    train.sort(key=lambda p: p.stem)
    val.sort(key=lambda p: p.stem)
    primary_map = {}
    for pair in list(train) + list(val):
        bits = presence.get(pair.stem, 0)
        present = [c for c in range(1, NUM_CLASSES) if bits & (1 << c)]
        primary_map[pair.stem] = min(present, key=lambda c: (presence_counts[c], c)) if present else 0
    return train, val, primary_map


def compute_class_weights(counts: Sequence[int], beta: float = 0.5, max_weight: float = 10.0) -> np.ndarray:
    """Sqrt-inverse-frequency weights, mean-normalised to 1.

    The square root is deliberately gentler than full inverse frequency: rare
    classes get a strong but not destabilising weight, and Dice loss provides
    additional class-balanced overlap supervision.
    """
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    weights = np.ones(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        if counts[c] > 0 and total > 0:
            freq = counts[c] / total
            weights[c] = (1.0 / freq) ** beta
        else:
            weights[c] = 1.0
    weights /= weights.mean()
    weights = np.clip(weights, 0.10, max_weight)
    weights /= weights.mean()
    return weights


def save_split_csv(path: Path, train: Sequence[Pair], val: Sequence[Pair], primary_map: Dict[str, int]) -> None:
    import pandas as pd

    rows = []
    for split, pairs in (("train", train), ("val", val)):
        for pair in pairs:
            rows.append(
                {
                    "split": split,
                    "stem": pair.stem,
                    "image": str(pair.image),
                    "mask": str(pair.mask),
                    "primary_class": int(primary_map.get(pair.stem, 0)),
                }
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_split_pairs(path: Path, train: Sequence[Pair], test: Sequence[Pair]) -> Tuple[List[Pair], List[Pair]]:
    import pandas as pd

    df = pd.read_csv(path)
    by_stem_train = {p.stem: p for p in train}
    train_pairs = [by_stem_train[s] for s in df.loc[df["split"] == "train", "stem"].tolist() if s in by_stem_train]
    val_pairs = [by_stem_train[s] for s in df.loc[df["split"] == "val", "stem"].tolist() if s in by_stem_train]
    if not train_pairs or not val_pairs:
        raise RuntimeError(f"Split file {path} does not contain both train and val rows")
    return train_pairs, val_pairs


# ---------------------------------------------------------------------------
# Prepared data bundle
# ---------------------------------------------------------------------------
@dataclass
class DataBundle:
    data_root: Path
    output_dir: Path
    train_pairs: List[Pair]
    val_pairs: List[Pair]
    test_pairs: List[Pair]
    mean: np.ndarray
    std: np.ndarray
    class_weights: np.ndarray
    class_counts: np.ndarray
    report: Dict[str, Any]


def prepare_data(
    data_root: str | Path,
    output_dir: str | Path,
    val_fraction: float = 0.15,
    seed: int = 42,
    force: bool = False,
    sample_images: int = 120,
) -> DataBundle:
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dirs = find_dataset_dirs(data_root)
    train_all = pair_files(dirs["train"]["images"], dirs["train"]["masks"])
    test_pairs = pair_files(dirs["test"]["images"], dirs["test"]["masks"])

    split_path = output_dir / "split.csv"
    report_path = output_dir / "dataset_report.json"
    weights_path = output_dir / "class_weights.json"
    stats_path = output_dir / "image_stats.json"

    cached = split_path.exists() and report_path.exists() and weights_path.exists() and stats_path.exists()
    if cached and not force:
        report = load_json(report_path)
        stats = load_json(stats_path)
        weights_payload = load_json(weights_path)
        train_pairs, val_pairs = load_split_pairs(split_path, train_all, test_pairs)
        class_counts = np.array([weights_payload["counts"][n] for n in SHORT_NAMES], dtype=np.int64)
        mean = np.array(stats["mean_rgb_01"], dtype=np.float32)
        std = np.array(stats["std_rgb_01"], dtype=np.float32)
        weights = np.array([weights_payload["weights"][n] for n in SHORT_NAMES], dtype=np.float32)
        print(f"[data] loaded cached split: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} test")
        return DataBundle(data_root, output_dir, train_pairs, val_pairs, test_pairs, mean, std, weights, class_counts, report)

    print("[data] scanning masks and building the dataset report (one-time cost)...")
    train_report = scan_split(train_all, "train", sample_images=sample_images, seed=seed)
    test_report = scan_split(test_pairs, "test", sample_images=0, seed=seed)
    presence = train_report.pop("presence")
    test_report.pop("presence", None)

    report = {
        "palette_rgb": PALETTE.tolist(),
        "class_names": CLASS_NAMES,
        "train": train_report,
        "test": test_report,
        "num_train_official": len(train_all),
        "num_test_official": len(test_pairs),
    }
    save_json(report_path, report)

    min_match = min(train_report["color_match_min"], test_report["color_match_min"])
    if min_match < MASK_MIN_COLOR_MATCH:
        raise RuntimeError(
            f"Mask colour validation failed (min exact match {min_match:.2%}). "
            f"Worst masks: {train_report['worst_color_matches'][:3]} / {test_report['worst_color_matches'][:3]}. "
            "Check PALETTE in oilspill/config.py against the actual mask colours."
        )

    train_pairs, val_pairs, primary_map = make_split(train_all, presence, val_fraction=val_fraction, seed=seed)
    save_split_csv(split_path, train_pairs, val_pairs, primary_map)

    counts = np.array([train_report["class_pixel_counts"][n] for n in SHORT_NAMES], dtype=np.int64)
    weights = compute_class_weights(counts)
    save_json(
        weights_path,
        {
            "counts": {n: int(counts[i]) for i, n in enumerate(SHORT_NAMES)},
            "pixel_fractions": {n: float(counts[i] / counts.sum()) for i, n in enumerate(SHORT_NAMES)},
            "weights": {n: float(weights[i]) for i, n in enumerate(SHORT_NAMES)},
            "method": "sqrt inverse frequency, clipped [0.1, 10], mean-normalised",
        },
    )
    mean = np.array(train_report["mean_rgb_01"], dtype=np.float32)
    std = np.array(train_report["std_rgb_01"], dtype=np.float32)
    save_json(stats_path, {"mean_rgb_01": mean.tolist(), "std_rgb_01": std.tolist()})

    print(f"[data] split: {len(train_pairs)} train / {len(val_pairs)} val / {len(test_pairs)} official test")
    print(f"[data] class pixel counts: {dict(zip(SHORT_NAMES, counts.tolist()))}")
    print(f"[data] class weights: {dict(zip(SHORT_NAMES, np.round(weights, 3).tolist()))}")
    print(f"[data] image mean={np.round(mean, 3).tolist()} std={np.round(std, 3).tolist()}")
    return DataBundle(data_root, output_dir, train_pairs, val_pairs, test_pairs, mean, std, weights, counts, report)


# ---------------------------------------------------------------------------
# Augmentation (image and mask are always transformed together)
# ---------------------------------------------------------------------------
def _pad_if_needed(img: np.ndarray, mask: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    pad_h = max(0, size - h)
    pad_w = max(0, size - w)
    if pad_h or pad_w:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="edge")
    return img, mask


def random_crop(
    img: np.ndarray,
    mask: np.ndarray,
    size: int,
    rare_crop_prob: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Random crop, sometimes centred on a rare-class pixel.

    Ships and oil spills are tiny; uniform crops would rarely contain enough of
    them.  With probability `rare_crop_prob` the crop centre is sampled from
    oil/look-alike/ship pixels, which is a justified form of importance
    sampling.  The crop is still a real, unmodified part of the image.
    """
    img, mask = _pad_if_needed(img, mask, size)
    h, w = img.shape[:2]
    y0 = x0 = 0
    placed_rare = False
    use_rare = random.random() < rare_crop_prob
    if use_rare:
        present = [c for c in (1, 2, 3) if np.any(mask == c)]
        if present:
            cls = random.choice(present)
            ys, xs = np.nonzero(mask == cls)
            k = random.randrange(len(ys))
            cy, cx = int(ys[k]), int(xs[k])
            jitter = max(1, size // 4)
            cy += random.randint(-jitter, jitter)
            cx += random.randint(-jitter, jitter)
            y0 = min(max(0, cy - size // 2), h - size)
            x0 = min(max(0, cx - size // 2), w - size)
            placed_rare = True
    if not placed_rare:
        y0 = random.randint(0, h - size)
        x0 = random.randint(0, w - size)
    return (
        np.ascontiguousarray(img[y0 : y0 + size, x0 : x0 + size]),
        np.ascontiguousarray(mask[y0 : y0 + size, x0 : x0 + size]),
    )


def augment_pair(img: np.ndarray, mask: np.ndarray, strength: str = "standard") -> Tuple[np.ndarray, np.ndarray]:
    """Geometric + SAR-appropriate intensity augmentation.

    Labels are only ever transformed with nearest-neighbour interpolation; no
    photometric operation is applied to the mask.
    """
    img = np.array(img, copy=True)
    mask = np.array(mask, copy=True)
    strong = strength == "strong"
    light = strength == "light"

    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if random.random() < (0.5 if not light else 0.25):
        img = np.ascontiguousarray(img[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    if not light and random.random() < 0.5:
        k = random.randint(1, 3)
        img = np.ascontiguousarray(np.rot90(img, k))
        mask = np.ascontiguousarray(np.rot90(mask, k))

    affine_prob = 0.8 if strong else (0.0 if light else 0.5)
    if random.random() < affine_prob:
        h, w = img.shape[:2]
        angle = random.uniform(-25, 25) if strong else random.uniform(-10, 10)
        scale = random.uniform(0.80, 1.20) if strong else random.uniform(0.90, 1.10)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        img = cv2.warpAffine(
            img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        mask = cv2.warpAffine(
            mask.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.int64)
        mask = np.clip(mask, 0, NUM_CLASSES - 1)

    if not light:
        if random.random() < (0.6 if strong else 0.4):
            gamma = random.uniform(0.70, 1.40) if strong else random.uniform(0.80, 1.25)
            img = (np.power(img.astype(np.float32) / 255.0, gamma) * 255.0).clip(0, 255).astype(np.uint8)
        if random.random() < (0.3 if strong else 0.2):
            sigma = random.uniform(2.0, 8.0) if strong else random.uniform(1.0, 4.0)
            noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
            img = (img.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
        if strong and random.random() < 0.3:
            # Multiplicative speckle, the dominant noise mechanism in SAR.
            speckle = np.random.normal(0.0, 0.08, img.shape).astype(np.float32)
            img = (img.astype(np.float32) * (1.0 + speckle)).clip(0, 255).astype(np.uint8)
        if strong and random.random() < 0.3:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12, 12)
            img = (img.astype(np.float32) * alpha + beta).clip(0, 255).astype(np.uint8)

    return np.ascontiguousarray(img), np.ascontiguousarray(mask.astype(np.int64))


def normalize_image(img: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    x = (x - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def colorize_labels(labels: np.ndarray, palette: np.ndarray = PALETTE) -> np.ndarray:
    labels = np.clip(labels.astype(np.int64), 0, len(palette) - 1)
    return palette[labels]


class OilSpillDataset(Dataset):
    """Loads native-resolution images/masks; training samples random crops."""

    def __init__(
        self,
        pairs: Sequence[Pair],
        train: bool = False,
        crop_size: int = 384,
        aug: str = "standard",
        rare_crop_prob: float = 0.5,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        samples_per_epoch: int = 1,
        cache_items: int = 64,
    ):
        if not pairs:
            raise ValueError("Empty dataset")
        self.pairs = list(pairs)
        self.train = bool(train)
        self.crop_size = int(crop_size)
        self.aug = aug
        self.rare_crop_prob = float(rare_crop_prob)
        self.mean = np.asarray(mean if mean is not None else np.zeros(3), dtype=np.float32)
        self.std = np.asarray(std if std is not None else np.ones(3), dtype=np.float32)
        self.samples_per_epoch = max(1, int(samples_per_epoch)) if train else 1
        self.cache_items = int(cache_items) if train else 0
        self._cache = OrderedDict()

    def __len__(self) -> int:
        return len(self.pairs) * self.samples_per_epoch

    def _load(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.cache_items > 0 and index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        pair = self.pairs[index]
        img = read_image_rgb(pair.image)
        mask, _ = read_mask_label(pair.mask, min_match=0.5)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.int64)
        if self.cache_items > 0:
            self._cache[index] = (img, mask)
            while len(self._cache) > self.cache_items:
                self._cache.popitem(last=False)
        return img, mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair_index = int(idx) % len(self.pairs)
        img, mask = self._load(pair_index)
        if self.train:
            img, mask = random_crop(img, mask, self.crop_size, self.rare_crop_prob)
            img, mask = augment_pair(img, mask, self.aug)
        tensor = torch.from_numpy(normalize_image(img, self.mean, self.std))
        return {
            "image": tensor,
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "name": self.pairs[pair_index].stem,
            "pair_index": pair_index,
        }
