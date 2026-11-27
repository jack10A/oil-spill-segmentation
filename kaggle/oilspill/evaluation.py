"""Load trained checkpoints and run the final official-test evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import MANDATORY_EXPERIMENTS, PALETTE, get_device, get_experiment, load_json
from .data import DataBundle, OilSpillDataset
from .inference import evaluate_test_and_save
from .losses import build_loss
from .models import build_model


def load_checkpoint_model(exp: Dict[str, Any], checkpoint: Path, device: torch.device):
    from .config import safe_torch_load

    ckpt = safe_torch_load(checkpoint, map_location="cpu")
    model = build_model(exp, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def evaluate_experiment(
    name: str,
    bundle: DataBundle,
    output_dir: str | Path,
    device: Optional[torch.device] = None,
    checkpoint: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    output_dir = Path(output_dir)
    exp_dir = output_dir / "experiments" / name
    exp = get_experiment(name, overrides)
    ckpt_path = Path(checkpoint) if checkpoint else (exp_dir / "best.pt")
    if not ckpt_path.exists():
        ckpt_path = exp_dir / "last.pt"
    if not ckpt_path.exists():
        print(f"[{name}] no checkpoint found in {exp_dir}; skipping test evaluation")
        return None
    device = device or get_device()
    model, ckpt = load_checkpoint_model(exp, ckpt_path, device)
    print(f"[{name}] evaluating {ckpt_path.name} (epoch {ckpt.get('epoch')}) on the official test set")

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) if exp["normalization"] == "imagenet" else bundle.mean
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32) if exp["normalization"] == "imagenet" else bundle.std
    test_ds = OilSpillDataset(
        bundle.test_pairs,
        train=False,
        mean=mean,
        std=std,
        samples_per_epoch=1,
        cache_items=0,
    )
    criterion = build_loss(
        exp["loss"],
        class_weights=torch.tensor(bundle.class_weights, dtype=torch.float32),
        ce_weight=float(exp["ce_weight"]),
        dice_weight=float(exp["dice_weight"]),
        focal_gamma=float(exp["focal_gamma"]),
        label_smoothing=float(exp["label_smoothing"]),
    ).to(device)
    metrics, _ = evaluate_test_and_save(
        model,
        test_ds,
        exp,
        exp_dir,
        output_dir,
        device,
        criterion=criterion,
    )
    print(
        f"[{name}] TEST mIoU={metrics['miou']:.4f} | pixel acc={metrics['pixel_accuracy']:.4f} | "
        f"oil Dice={metrics['dice']['oil']} | look-alike Dice={metrics['dice']['lookalike']} | "
        f"ship Dice={metrics['dice']['ships']}"
    )
    return metrics


def evaluate_all(
    names: Sequence[str],
    bundle: DataBundle,
    output_dir: str | Path,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, Any]]:
    results = {}
    for name in names:
        metrics = evaluate_experiment(name, bundle, output_dir, device=device)
        if metrics is not None:
            results[name] = metrics
    from .artifacts import build_summary

    build_summary(output_dir)
    return results
