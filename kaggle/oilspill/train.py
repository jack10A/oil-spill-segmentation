"""Training loop, staged fine-tuning, checkpointing and experiment runner."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (
    CLASS_NAMES,
    NUM_CLASSES,
    PALETTE,
    SHORT_NAMES,
    atomic_torch_save,
    count_parameters,
    format_seconds,
    get_device,
    load_json,
    save_json,
    seed_everything,
    seed_worker,
    timestamp,
    total_parameters,
)
from .data import DataBundle, OilSpillDataset
from .inference import evaluate_dataset
from .losses import build_loss
from .metrics import flatten_metrics
from .models import build_model, set_backbone_trainable


class WarmupCosine:
    """Per-group warmup + cosine decay without depending on scheduler internals."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        eta_min_ratio: float = 0.01,
    ):
        self.optimizer = optimizer
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.total_epochs = max(1, int(total_epochs))
        self.eta_min_ratio = float(eta_min_ratio)
        self.last_lrs = list(self.base_lrs)

    def set_epoch(self, epoch: int) -> List[float]:
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            factor = 0.10 + 0.90 * float(epoch + 1) / float(self.warmup_epochs)
        else:
            progress = (epoch - self.warmup_epochs) / max(1, self.total_epochs - self.warmup_epochs)
            progress = min(max(progress, 0.0), 1.0)
            factor = self.eta_min_ratio + (1.0 - self.eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        lrs = [base * factor for base in self.base_lrs]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self.last_lrs = lrs
        return lrs


def _discriminative_groups(model: nn.Module, exp: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not hasattr(model, "backbone"):
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": float(exp["lr"]), "name": "all"}]
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": float(exp["backbone_lr"]), "name": "backbone"})
    groups.append({"params": head, "lr": float(exp["lr"]), "name": "head"})
    return groups


def build_optimizer(model: nn.Module, exp: Dict[str, Any]) -> torch.optim.Optimizer:
    groups = _discriminative_groups(model, exp)
    return torch.optim.AdamW(groups, weight_decay=float(exp["weight_decay"]))


def configure_stage(model: nn.Module, exp: Dict[str, Any], epoch: int) -> str:
    if exp["model"] != "deeplabv3plus":
        return "all"
    if not exp.get("freeze_backbone", False):
        set_backbone_trainable(model, "all")
        return "all"
    if epoch < int(exp["unfreeze_epoch"]):
        set_backbone_trainable(model, "none")
        return "head_only"
    set_backbone_trainable(model, "layer4")
    return "layer4"


def build_train_loader(dataset: OilSpillDataset, exp: Dict[str, Any], device: torch.device) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(exp["seed"]))
    workers = int(exp.get("num_workers", 4))
    return DataLoader(
        dataset,
        batch_size=int(exp["batch_size"]),
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= int(exp["batch_size"]),
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    exp: Dict[str, Any],
) -> Tuple[float, float]:
    model.train()
    accum = max(1, int(exp.get("grad_accum", 1)))
    use_amp = bool(exp.get("amp", True) and device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_samples = 0
    start = time.time()

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks) / accum
        scaler.scale(loss).backward()
        if ((step + 1) % accum == 0) or (step + 1 == len(loader)):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=float(exp.get("grad_clip", 1.0)),
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        batch_size = images.shape[0]
        total_loss += float(loss.item()) * accum * batch_size
        total_samples += batch_size

    return total_loss / max(1, total_samples), time.time() - start


def _load_resume(
    model: nn.Module,
    ckpt_path: Path,
) -> Tuple[int, List[Dict[str, Any]], float, int, int, Optional[Dict[str, Any]]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    start_epoch = int(ckpt.get("epoch", 0))
    history = list(ckpt.get("history", []))
    best_score = float(ckpt.get("best_score", -1e9))
    best_epoch = int(ckpt.get("best_epoch", 0))
    bad_epochs = int(ckpt.get("bad_epochs", 0))
    return start_epoch, history, best_score, best_epoch, bad_epochs, ckpt


def train_experiment(
    exp: Dict[str, Any],
    bundle: DataBundle,
    output_dir: str | Path,
    device: Optional[torch.device] = None,
    max_hours: float = 0.0,
    resume: bool = True,
    force: bool = False,
) -> List[Dict[str, Any]]:
    from .artifacts import plot_history

    output_dir = Path(output_dir)
    exp_dir = output_dir / "experiments" / exp["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    done_path = exp_dir / "done.json"
    if done_path.exists() and not force:
        done = load_json(done_path, {})
        if done.get("status") in {"completed", "early_stopped"}:
            print(f"[{exp['name']}] already finished ({done.get('status')}); skipping. Use force=True to rerun.")
            return load_json(exp_dir / "history.json", [])
    if force:
        resume = False

    device = device or get_device()
    seed_everything(int(exp["seed"]))
    save_json(exp_dir / "experiment_config.json", exp)
    save_json(exp_dir / "status.json", {"status": "running", "started_at": timestamp()})

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) if exp["normalization"] == "imagenet" else bundle.mean
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32) if exp["normalization"] == "imagenet" else bundle.std

    train_ds = OilSpillDataset(
        bundle.train_pairs,
        train=True,
        crop_size=int(exp["crop_size"]),
        aug=str(exp["aug"]),
        rare_crop_prob=float(exp["rare_crop_prob"]),
        mean=mean,
        std=std,
        samples_per_epoch=int(exp["samples_per_epoch"]),
        cache_items=64,
    )
    val_ds = OilSpillDataset(
        bundle.val_pairs,
        train=False,
        mean=mean,
        std=std,
        samples_per_epoch=1,
        cache_items=0,
    )
    train_loader = build_train_loader(train_ds, exp, device)
    print(
        f"[{exp['name']}] model={exp['model']} loss={exp['loss']} aug={exp['aug']} | "
        f"train={len(bundle.train_pairs)} val={len(bundle.val_pairs)} | "
        f"crops/epoch={len(train_ds)} batches={len(train_loader)} batch={exp['batch_size']}x{exp['grad_accum']}"
    )

    model = build_model(exp, pretrained=bool(exp["pretrained"])).to(device)
    criterion = build_loss(
        exp["loss"],
        class_weights=torch.tensor(bundle.class_weights, dtype=torch.float32),
        ce_weight=float(exp["ce_weight"]),
        dice_weight=float(exp["dice_weight"]),
        focal_gamma=float(exp["focal_gamma"]),
        label_smoothing=float(exp["label_smoothing"]),
    ).to(device)

    last_path = exp_dir / "last.pt"
    best_path = exp_dir / "best.pt"
    start_epoch = 0
    history: List[Dict[str, Any]] = []
    best_score = -1e9
    best_epoch = 0
    bad_epochs = 0
    if resume and last_path.exists():
        try:
            start_epoch, history, best_score, best_epoch, bad_epochs, _ = _load_resume(model, last_path)
            print(f"[{exp['name']}] resumed from epoch {start_epoch} (best epoch {best_epoch}, score {best_score:.4f})")
        except Exception as exc:
            print(f"[{exp['name']}] could not resume ({exc}); starting from scratch")
            start_epoch, history, best_score, best_epoch, bad_epochs = 0, [], -1e9, 0, 0

    epochs = int(exp["epochs"])
    if start_epoch >= epochs:
        print(f"[{exp['name']}] already at epoch {start_epoch}/{epochs}; nothing to do")
        return history

    # Initial stage (frozen head / layer4 / full).
    stage = configure_stage(model, exp, start_epoch)
    optimizer = build_optimizer(model, exp)
    if stage == "head_only":
        stage_start, stage_total = 0, max(1, int(exp["unfreeze_epoch"]))
        scheduler = WarmupCosine(optimizer, warmup_epochs=1, total_epochs=stage_total)
    elif stage == "layer4":
        stage_start = int(exp["unfreeze_epoch"])
        stage_total = max(1, epochs - stage_start)
        scheduler = WarmupCosine(optimizer, warmup_epochs=0, total_epochs=stage_total)
    else:
        stage_start, stage_total = 0, epochs
        scheduler = WarmupCosine(optimizer, warmup_epochs=int(exp["warmup_epochs"]), total_epochs=epochs)

    if resume and last_path.exists():
        try:
            ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
            if ckpt.get("optimizer") is not None and len(ckpt["optimizer"]["param_groups"]) == len(optimizer.param_groups):
                optimizer.load_state_dict(ckpt["optimizer"])
                print(f"[{exp['name']}] optimizer state restored")
        except Exception as exc:
            print(f"[{exp['name']}] optimizer state not restored ({exc})")

    use_amp = bool(exp.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(
        f"[{exp['name']}] device={device} params={total_parameters(model):,} "
        f"(trainable {count_parameters(model):,}) stage={stage} amp={use_amp}"
    )

    deadline = time.time() + float(max_hours) * 3600.0 if max_hours and max_hours > 0 else None
    training_start = time.time()
    status = "completed"
    for epoch in range(start_epoch, epochs):
        if deadline is not None and time.time() > deadline:
            status = "time_budget"
            print(f"[{exp['name']}] time budget reached before epoch {epoch + 1}")
            break

        # Staged unfreeze for DeepLabV3+.
        if (
            exp["model"] == "deeplabv3plus"
            and exp.get("freeze_backbone", False)
            and epoch == int(exp["unfreeze_epoch"])
            and stage == "head_only"
        ):
            print(f"[{exp['name']}] epoch {epoch + 1}: unfreezing ResNet layer4 (backbone LR={exp['backbone_lr']})")
            stage = configure_stage(model, exp, epoch)
            optimizer = build_optimizer(model, exp)
            stage_start = epoch
            stage_total = max(1, epochs - epoch)
            scheduler = WarmupCosine(optimizer, warmup_epochs=0, total_epochs=stage_total)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        lrs = scheduler.set_epoch(epoch - stage_start)
        epoch_start = time.time()
        train_loss, train_seconds = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, exp)
        val_metrics, _, _ = evaluate_dataset(
            model,
            val_ds,
            exp,
            device,
            criterion=criterion,
            compute_per_image=False,
            desc=f"val {epoch + 1}/{epochs}",
        )
        scheduler_lrs = list(lrs)
        score = float(val_metrics["composite"] if exp["selection_metric"] == "composite" else val_metrics["miou"])

        row: Dict[str, Any] = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "score": score,
            "lr_head": float(scheduler_lrs[-1]),
            "lr_backbone": float(scheduler_lrs[0]) if len(scheduler_lrs) > 1 else None,
            "train_seconds": float(train_seconds),
            "epoch_seconds": float(time.time() - epoch_start),
            "timestamp": timestamp(),
            "stage": stage,
        }
        row.update(flatten_metrics(val_metrics, prefix="val_"))
        history.append(row)

        save_json(exp_dir / "history.json", history)
        try:
            import pandas as pd

            pd.DataFrame(history).to_csv(exp_dir / "history.csv", index=False)
        except Exception:
            pass

        improved = score > best_score + float(exp["min_delta"])
        if improved:
            best_score = score
            best_epoch = epoch + 1
            bad_epochs = 0
            payload = {
                "model": model.state_dict(),
                "experiment": exp["name"],
                "experiment_config": exp,
                "epoch": epoch + 1,
                "score": score,
                "metrics": val_metrics,
                "class_weights": bundle.class_weights.tolist(),
                "class_names": CLASS_NAMES,
                "palette_rgb": PALETTE.tolist(),
                "trained_at": timestamp(),
            }
            atomic_torch_save(payload, best_path)
            save_json(exp_dir / "metrics_val_best.json", val_metrics)
        else:
            bad_epochs += 1

        last_payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "experiment": exp["name"],
            "experiment_config": exp,
            "epoch": epoch + 1,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "history": history,
            "class_weights": bundle.class_weights.tolist(),
            "class_names": CLASS_NAMES,
        }
        atomic_torch_save(last_payload, last_path)

        val_loss_text = f"{val_metrics['loss']:.4f}" if val_metrics.get("loss") is not None else "n/a"
        print(
            f"[{exp['name']}] {epoch + 1:03d}/{epochs} | train {train_loss:.4f} | "
            f"val {val_loss_text} | mIoU {val_metrics['miou']:.4f} | "
            f"rareDice {val_metrics['rare_dice']:.4f} | score {score:.4f} | "
            f"lr {scheduler_lrs[-1]:.2e} | {format_seconds(time.time() - epoch_start)}"
        )

        if bad_epochs >= int(exp["patience"]):
            status = "early_stopped"
            print(f"[{exp['name']}] early stopping after {bad_epochs} epochs without improvement")
            break
        if deadline is not None and time.time() > deadline:
            status = "time_budget"
            print(f"[{exp['name']}] time budget reached after epoch {epoch + 1}")
            break

    elapsed = time.time() - training_start
    plot_history(history, exp_dir / "training_curves.png", title=exp["name"])
    summary = {
        "experiment": exp["name"],
        "status": status,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "epochs_completed": len(history),
        "epochs_planned": epochs,
        "duration_sec": elapsed,
        "duration_human": format_seconds(elapsed),
        "finished_at": timestamp(),
        "parameters": total_parameters(model),
        "trainable_parameters": count_parameters(model),
        "config": exp,
    }
    save_json(exp_dir / "done.json" if status in {"completed", "early_stopped"} else exp_dir / "status.json", summary)
    save_json(exp_dir / "training_summary.json", summary)
    print(f"[{exp['name']}] finished with status={status}, best epoch={best_epoch}, best score={best_score:.4f}, time={format_seconds(elapsed)}")
    return history
