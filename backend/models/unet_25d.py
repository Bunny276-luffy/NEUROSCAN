"""
2.5D DropBlock / Spatial-Dropout U-Net for Medical Image Segmentation.

Input:
    [B, 3, H, W] — either 2.5D adjacent-slice triplet [z-1, z, z+1]
    (with 2D single-slice replication fallback [z, z, z]) or 3-channel MRI
    (e.g., pre-contrast, FLAIR, post-contrast).
Output:
    [B, 1, H, W] — raw segmentation logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConvBlock(nn.Module):
    """Conv -> GroupNorm/BatchNorm -> ReLU -> Spatial Dropout -> Conv -> BN -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        layers.extend([
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet25DDropBlock(nn.Module):
    """
    4-stage 2.5D U-Net with Spatial Dropout2d (DropBlock-style channel/spatial regularization).

    With init_features=32: ~7.76M parameters (~30 MB FP32 ONNX, single self-contained file).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        init_features: int = 32,
        dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        f = init_features

        self.enc1 = DoubleConvBlock(in_channels, f, dropout_p=0.0)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConvBlock(f, f * 2, dropout_p=dropout_p * 0.5)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConvBlock(f * 2, f * 4, dropout_p=dropout_p)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConvBlock(f * 4, f * 8, dropout_p=dropout_p)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConvBlock(f * 8, f * 16, dropout_p=min(0.4, dropout_p * 1.5))

        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConvBlock(f * 16, f * 8, dropout_p=dropout_p)
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConvBlock(f * 8, f * 4, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConvBlock(f * 4, f * 2, dropout_p=dropout_p * 0.5)
        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = DoubleConvBlock(f * 2, f, dropout_p=0.0)

        self.head = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([self._pad_to(d4, e4), e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([self._pad_to(d3, e3), e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([self._pad_to(d2, e2), e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([self._pad_to(d1, e1), e1], dim=1))
        return self.head(d1)

    @staticmethod
    def _pad_to(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def enable_mc_dropout(self) -> None:
        """Keep BatchNorm in eval mode while enabling Spatial Dropout2d for MC sampling."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()


class DiceFocalBoundaryLoss(nn.Module):
    """
    Combined soft Dice + Binary Focal + Boundary (Sobel-gradient) loss on raw logits.
    Addresses extreme tumor/background class imbalance and sharpens lesion margins.
    """

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.35,
        boundary_weight: float = 0.15,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.75,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.smooth = smooth

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(-1, -2).contiguous()
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _boundary_map(self, tensor: torch.Tensor) -> torch.Tensor:
        sx = self.sobel_x.to(dtype=tensor.dtype, device=tensor.device)
        sy = self.sobel_y.to(dtype=tensor.dtype, device=tensor.device)
        gx = F.conv2d(tensor, sx, padding=1)
        gy = F.conv2d(tensor, sy, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        probs = torch.sigmoid(logits)

        # 1. Soft Dice loss (per-sample averaged for stability on empty slices)
        p_flat = probs.view(probs.size(0), -1)
        t_flat = targets.view(targets.size(0), -1)
        inter = (p_flat * t_flat).sum(dim=1)
        denom = p_flat.sum(dim=1) + t_flat.sum(dim=1)
        dice_loss = (1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)).mean()

        # 2. Binary Focal loss (directly on raw logits — NO double sigmoid!)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        focal_loss = (alpha_t * ((1.0 - pt) ** self.focal_gamma) * bce).mean()

        # 3. Boundary edge alignment loss
        pred_edges = self._boundary_map(probs)
        true_edges = self._boundary_map(targets)
        boundary_loss = F.smooth_l1_loss(pred_edges, true_edges)

        return (
            self.dice_weight * dice_loss
            + self.focal_weight * focal_loss
            + self.boundary_weight * boundary_loss
        )
