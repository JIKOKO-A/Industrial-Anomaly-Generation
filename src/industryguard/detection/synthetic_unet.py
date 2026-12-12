"""U-Net pixel classifier trained with synthetic anomaly masks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _group_count(channels: int) -> int:
    return math.gcd(channels, 8)


class _ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.SiLU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.SiLU(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layers(inputs)


class SyntheticAnomalyUNet(nn.Module):
    """Predict a one-channel anomaly logit map from an RGB image."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8")

        self.encoder0 = _ConvBlock(3, base_channels)
        self.downsample1 = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.encoder1 = _ConvBlock(base_channels * 2, base_channels * 2)
        self.downsample2 = nn.Conv2d(
            base_channels * 2, base_channels * 4, 4, stride=2, padding=1
        )
        self.middle = _ConvBlock(base_channels * 4, base_channels * 4)
        self.up_projection1 = nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1)
        self.decoder1 = _ConvBlock(base_channels * 4, base_channels * 2)
        self.up_projection0 = nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        self.decoder0 = _ConvBlock(base_channels * 2, base_channels)
        self.output = nn.Conv2d(base_channels, 1, 1)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("images must have shape (batch, 3, height, width)")
        if images.shape[-2] % 4 or images.shape[-1] % 4:
            raise ValueError("image height and width must be divisible by four")

        skip0 = self.encoder0(images)
        skip1 = self.encoder1(self.downsample1(skip0))
        hidden = self.middle(self.downsample2(skip1))
        hidden = F.interpolate(hidden, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        hidden = self.decoder1(
            torch.cat((self.up_projection1(hidden), skip1), dim=1)
        )
        hidden = F.interpolate(hidden, size=skip0.shape[-2:], mode="bilinear", align_corners=False)
        hidden = self.decoder0(torch.cat((self.up_projection0(hidden), skip0), dim=1))
        return self.output(hidden)
