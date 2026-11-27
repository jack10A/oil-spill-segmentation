"""U-Net (from scratch) and DeepLabV3+ (pretrained ResNet-50 encoder)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50


# ---------------------------------------------------------------------------
# U-Net from scratch
# ---------------------------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_ch * 2, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """Classic five-level U-Net with skip connections and a 5-class head."""

    def __init__(self, in_channels: int = 3, num_classes: int = 5, base: int = 32, dropout: float = 0.2):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16)
        self.bottleneck = DoubleConv(base * 16, base * 16, dropout=dropout)
        self.up4 = Up(base * 16, base * 8, dropout=dropout * 0.5)
        self.up3 = Up(base * 8, base * 4, dropout=dropout * 0.25)
        self.up2 = Up(base * 4, base * 2)
        self.up1 = Up(base * 2, base)
        self.out = nn.Conv2d(base, num_classes, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)            # /1
        x2 = self.down1(x1)         # /2
        x3 = self.down2(x2)         # /4
        x4 = self.down3(x3)         # /8
        x5 = self.down4(x4)         # /16
        x5 = self.bottleneck(x5)
        x = self.up4(x5, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        return self.out(x)


# ---------------------------------------------------------------------------
# DeepLabV3+ with an ImageNet-pretrained ResNet-50 encoder
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dilation: int = 1):
        padding = dilation if kernel == 3 else 0
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling with image-level pooling."""

    def __init__(self, in_ch: int, out_ch: int = 256, rates=(6, 12, 18), dropout: float = 0.1):
        super().__init__()
        self.branches = nn.ModuleList(
            [ConvBNReLU(in_ch, out_ch, kernel=1)]
            + [ConvBNReLU(in_ch, out_ch, kernel=3, dilation=r) for r in rates]
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_ch, out_ch, kernel=1),
        )
        self.project = nn.Sequential(
            nn.Conv2d(out_ch * (len(rates) + 2), out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        features = [branch(x) for branch in self.branches]
        pooled = F.interpolate(self.pool(x), size=size, mode="bilinear", align_corners=False)
        features.append(pooled)
        return self.project(torch.cat(features, dim=1))


def set_bn_eval(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.BatchNorm2d):
            child.eval()


class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ (Chen et al., 2018) with a torchvision ResNet-50 encoder.

    The encoder is initialised from ImageNet weights.  `replace_stride_with_dilation`
    gives output stride 16, and the low-level /4 features feed the decoder, as in
    the original architecture.
    """

    def __init__(
        self,
        num_classes: int = 5,
        in_channels: int = 3,
        pretrained: bool = True,
        aspp_channels: int = 256,
        decoder_channels: int = 256,
        dropout: float = 0.1,
        freeze_backbone_bn: bool = True,
    ):
        super().__init__()
        if in_channels != 3:
            raise ValueError("The pretrained ResNet-50 encoder expects 3 input channels")
        weights = None
        if pretrained:
            try:
                weights = ResNet50_Weights.IMAGENET1K_V2
            except AttributeError:  # older torchvision
                weights = ResNet50_Weights.IMAGENET1K_V1
        try:
            backbone = resnet50(weights=weights, replace_stride_with_dilation=[False, False, True])
        except Exception as exc:
            raise RuntimeError(
                "Could not create/download the ImageNet ResNet-50 weights. On Kaggle enable "
                "Internet in the notebook settings, or attach the torchvision weight file as "
                "a dataset. You can debug with pretrained=False."
            ) from exc
        # The classification head is not used by the segmenter.
        del backbone.fc
        del backbone.avgpool
        self.backbone = backbone
        self.freeze_backbone_bn = bool(freeze_backbone_bn)

        self.aspp = ASPP(2048, aspp_channels, rates=(6, 12, 18), dropout=dropout)
        self.low_proj = ConvBNReLU(256, 48, kernel=1)
        self.decoder = nn.Sequential(
            ConvBNReLU(48 + aspp_channels, decoder_channels, kernel=3),
            ConvBNReLU(decoder_channels, decoder_channels, kernel=3),
            nn.Dropout2d(dropout),
        )
        self.classifier = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_backbone_bn:
            # Small batches make encoder BN statistics noisy; keep the
            # pretrained running statistics for the whole fine-tuning run.
            set_bn_eval(self.backbone)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        low = b.layer1(x)       # /4, 256 channels
        x = b.layer2(low)       # /8
        x = b.layer3(x)         # /16
        high = b.layer4(x)      # /16 (dilated), 2048 channels
        high = self.aspp(high)
        low = self.low_proj(low)
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([low, high], dim=1))
        x = self.classifier(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def set_backbone_trainable(model: nn.Module, mode: str) -> None:
    """mode: 'none' (head only), 'layer4', or 'all'."""
    if not hasattr(model, "backbone"):
        return
    for name, param in model.backbone.named_parameters():
        if mode == "all":
            param.requires_grad = True
        elif mode == "layer4":
            param.requires_grad = name.startswith("layer4.")
        elif mode == "none":
            param.requires_grad = False
        else:
            raise ValueError(mode)


def build_model(exp: dict, num_classes: int = 5, pretrained: Optional[bool] = None) -> nn.Module:
    pretrained = exp.get("pretrained", True) if pretrained is None else pretrained
    if exp["model"] == "unet":
        return UNet(
            in_channels=3,
            num_classes=num_classes,
            base=int(exp.get("base_channels", 32)),
            dropout=float(exp.get("dropout", 0.2)),
        )
    if exp["model"] == "deeplabv3plus":
        return DeepLabV3Plus(
            num_classes=num_classes,
            in_channels=3,
            pretrained=bool(pretrained),
            dropout=float(exp.get("dropout", 0.1)),
            freeze_backbone_bn=bool(exp.get("freeze_backbone_bn", True)),
        )
    raise ValueError(f"Unknown model '{exp['model']}'")
