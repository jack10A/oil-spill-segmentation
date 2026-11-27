"""Class-weighted Cross-Entropy / Focal and multi-class Dice losses."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multi-class Dice loss (one-vs-rest, averaged over classes).

    Classes absent from a batch contribute a constant 1 (zero gradient), which
    is the standard behaviour and keeps the loss well defined.
    """

    def __init__(self, include_background: bool = True, smooth: float = 1.0):
        super().__init__()
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = torch.softmax(logits.float(), dim=1)
        one_hot = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        if not self.include_background:
            dice = dice[1:]
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha weights."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else torch.ones(1))
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=1)
        log_pt = log_probs.gather(1, target.long().unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        if self.alpha.numel() > 1:
            alpha_t = self.alpha.to(logits.device)[target.long()]
        else:
            alpha_t = 1.0
        loss = -alpha_t * (1.0 - pt).pow(self.gamma) * log_pt
        return loss.mean()


class CombinedLoss(nn.Module):
    """`ce_dice`, `focal_dice`, `ce` or `focal` with optional class weights."""

    def __init__(
        self,
        kind: str = "ce_dice",
        class_weights: Optional[torch.Tensor] = None,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.05,
        focal_alpha: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.kind = kind
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        weights = class_weights.float() if class_weights is not None else None
        self.ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
        alpha = focal_alpha.float() if focal_alpha is not None else None
        self.focal = FocalLoss(alpha=alpha, gamma=focal_gamma)
        self.dice = DiceLoss(include_background=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind.startswith("focal"):
            base = self.focal(logits, target)
        else:
            base = self.ce(logits, target)
        loss = self.ce_weight * base
        if self.kind.endswith("dice"):
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


def build_loss(
    kind: str,
    class_weights: Optional[torch.Tensor],
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.05,
) -> CombinedLoss:
    if kind not in {"ce", "ce_dice", "focal", "focal_dice"}:
        raise ValueError(f"Unknown loss '{kind}'")
    focal_alpha = None
    if kind.startswith("focal") and class_weights is not None:
        # Alpha is a relative class prior; keep it milder than the CE weights.
        focal_alpha = class_weights.clamp(0.25, 4.0)
        focal_alpha = focal_alpha / focal_alpha.mean()
    return CombinedLoss(
        kind=kind,
        class_weights=class_weights,
        ce_weight=ce_weight,
        dice_weight=dice_weight,
        focal_gamma=focal_gamma,
        label_smoothing=label_smoothing,
        focal_alpha=focal_alpha,
    )
