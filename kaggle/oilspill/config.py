"""Constants, experiment definitions and small shared utilities."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Dataset constants (validated against the Kaggle masks in `prepare_data`)
# ---------------------------------------------------------------------------
CLASS_NAMES = ["Sea surface", "Oil spill", "Look-alike", "Ships", "Land"]
SHORT_NAMES = ["sea", "oil", "lookalike", "ships", "land"]
NUM_CLASSES = 5

# Class ID -> RGB colour used by the course notebook / Kaggle masks.
PALETTE = np.array(
    [
        [0, 0, 0],        # 0 sea surface
        [0, 255, 255],    # 1 oil spill (cyan)
        [255, 0, 0],      # 2 look-alike (red)
        [153, 76, 0],     # 3 ships (brown)
        [0, 153, 0],      # 4 land (green)
    ],
    dtype=np.uint8,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Masks produced by the dataset are exact palette colours.  A lower fraction
# means the palette is wrong (or the mask is not a label map) and must be fixed
# before training; nearest-colour decoding is only a safety net for tiny
# anti-aliasing artefacts.
MASK_MIN_COLOR_MATCH = 0.90

# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------
# Five documented experiments:
#   U-Net A : class-weighted CE + Dice, standard augmentation
#   U-Net B : Focal + Dice (same architecture/augmentation -> fair loss test)
#   DeepLab A: pretrained encoder frozen, then layer4 unfrozen (staged)
#   DeepLab B: full fine-tuning (same loss/augmentation as A -> fair test)
#   DeepLab C: full fine-tuning + Focal/Dice + stronger augmentation (optional
#              "best accuracy" recipe; clearly documented as multi-factor)
#
# All experiments train on 384x384 rare-class-aware crops and are evaluated at
# full 1250x650 resolution with overlapping sliding windows.

def _base() -> Dict[str, Any]:
    return {
        "model": "unet",
        "loss": "ce_dice",
        "aug": "standard",
        "normalization": "dataset",
        "epochs": 60,
        "batch_size": 16,
        "grad_accum": 1,
        "lr": 3.0e-4,                 # head / whole-network LR
        "backbone_lr": 1.0e-4,        # used only by DeepLab
        "weight_decay": 1.0e-4,
        "warmup_epochs": 3,
        "label_smoothing": 0.05,
        "focal_gamma": 2.0,
        "ce_weight": 1.0,
        "dice_weight": 1.0,
        "patience": 15,
        "min_delta": 5.0e-4,
        "crop_size": 384,
        "samples_per_epoch": 4,       # random crops drawn per training image
        "rare_crop_prob": 0.50,
        "tile_size": 384,
        "tile_stride": 288,
        "val_batch_size": 16,         # tiles per forward during inference
        "freeze_backbone": False,
        "unfreeze_epoch": 8,
        "freeze_backbone_bn": True,
        "pretrained": True,
        "base_channels": 32,
        "dropout": 0.20,
        "selection_metric": "composite",
        "amp": True,
        "num_workers": 4,
        "seed": 42,
    }


EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "unet_ce_dice": {
        **_base(),
        "model": "unet",
        "loss": "ce_dice",
        "aug": "standard",
        "epochs": 60,
        "batch_size": 16,
        "patience": 15,
    },
    "unet_focal_dice": {
        **_base(),
        "model": "unet",
        "loss": "focal_dice",
        "aug": "standard",           # identical to unet_ce_dice (fair loss test)
        "epochs": 60,
        "batch_size": 16,
        "patience": 15,
    },
    "deeplab_head_ce_dice": {
        **_base(),
        "model": "deeplabv3plus",
        "loss": "ce_dice",
        "aug": "standard",
        "normalization": "imagenet",
        "epochs": 35,
        "batch_size": 8,
        "grad_accum": 2,             # effective batch = 16
        "lr": 1.0e-3,                # head LR during frozen stage
        "backbone_lr": 5.0e-5,       # layer4 LR after unfreezing
        "warmup_epochs": 1,
        "freeze_backbone": True,
        "unfreeze_epoch": 8,
        "patience": 12,
    },
    "deeplab_full_ce_dice": {
        **_base(),
        "model": "deeplabv3plus",
        "loss": "ce_dice",
        "aug": "standard",           # identical to deeplab_head_ce_dice
        "normalization": "imagenet",
        "epochs": 35,
        "batch_size": 8,
        "grad_accum": 2,
        "lr": 5.0e-4,
        "backbone_lr": 1.0e-4,
        "warmup_epochs": 2,
        "freeze_backbone": False,
        "patience": 12,
    },
    "deeplab_full_focal_dice": {
        **_base(),
        "model": "deeplabv3plus",
        "loss": "focal_dice",
        "aug": "strong",
        "normalization": "imagenet",
        "epochs": 40,
        "batch_size": 8,
        "grad_accum": 2,
        "lr": 5.0e-4,
        "backbone_lr": 1.0e-4,
        "warmup_epochs": 2,
        "freeze_backbone": False,
        "patience": 12,
    },
}

MANDATORY_EXPERIMENTS = [
    "unet_ce_dice",
    "unet_focal_dice",
    "deeplab_head_ce_dice",
    "deeplab_full_ce_dice",
]
ALL_EXPERIMENTS = list(EXPERIMENTS.keys())


def get_experiment(name: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if name not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment '{name}'. Choose from {list(EXPERIMENTS)}")
    exp = dict(EXPERIMENTS[name])
    exp["name"] = name
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                exp[key] = value
    return exp


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def jsonable(obj: Any) -> Any:
    """Recursively make numpy/path objects JSON serialisable."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(jsonable(payload), fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_torch_save(payload: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def safe_torch_load(path: Path, map_location: Any = "cpu") -> Any:
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older PyTorch
        return torch.load(path, map_location=map_location)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        # Faster kernels; tiny run-to-run differences are possible.
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def total_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def format_seconds(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
