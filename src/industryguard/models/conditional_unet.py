"""Compact conditional U-Net for localized image diffusion."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _group_count(channels: int) -> int:
    return math.gcd(channels, 8)


def _time_embedding(timesteps: Tensor, dimensions: int) -> Tensor:
    half_dimensions = dimensions // 2
    frequencies = torch.exp(
        -math.log(10_000)
        * torch.arange(half_dimensions, device=timesteps.device, dtype=torch.float32)
        / max(half_dimensions - 1, 1)
    )
    phases = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat((phases.sin(), phases.cos()), dim=1)
    if dimensions % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class TimeResidualBlock(nn.Module):
    """Residual convolution block with an additive diffusion-time embedding."""

    def __init__(self, input_channels: int, output_channels: int, time_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(input_channels), input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_channels, output_channels)
        self.norm2 = nn.GroupNorm(_group_count(output_channels), output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.shortcut = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(self, inputs: Tensor, time_embedding: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = hidden + self.time_projection(F.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.shortcut(inputs)


class ConditionalUNet(nn.Module):
    """Predict diffusion noise conditioned on a healthy image and spatial mask.

    The concatenated input has seven channels: noisy target RGB, healthy
    condition RGB, and a one-channel mask. Image height and width must be
    divisible by four.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8")

        time_channels = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )

        self.input_conv = nn.Conv2d(7, base_channels, 3, padding=1)
        self.full_resolution = TimeResidualBlock(base_channels, base_channels, time_channels)

        self.downsample1 = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.half_resolution = TimeResidualBlock(
            base_channels * 2, base_channels * 2, time_channels
        )
        self.downsample2 = nn.Conv2d(
            base_channels * 2, base_channels * 4, 4, stride=2, padding=1
        )
        self.low_resolution = TimeResidualBlock(
            base_channels * 4, base_channels * 4, time_channels
        )
        self.middle = TimeResidualBlock(base_channels * 4, base_channels * 4, time_channels)

        self.upsample1 = nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1)
        self.merge1 = TimeResidualBlock(base_channels * 4, base_channels * 2, time_channels)
        self.upsample2 = nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        self.merge2 = TimeResidualBlock(base_channels * 2, base_channels, time_channels)
        self.output_norm = nn.GroupNorm(_group_count(base_channels), base_channels)
        self.output_conv = nn.Conv2d(base_channels, 3, 3, padding=1)

    def forward(
        self,
        noisy_image: Tensor,
        condition_image: Tensor,
        mask: Tensor,
        timesteps: Tensor,
    ) -> Tensor:
        if noisy_image.ndim != 4 or noisy_image.shape[1] != 3:
            raise ValueError("noisy_image must have shape (batch, 3, height, width)")
        if condition_image.shape != noisy_image.shape:
            raise ValueError("condition_image and noisy_image must have identical shapes")
        expected_mask_shape = (
            noisy_image.shape[0],
            1,
            noisy_image.shape[2],
            noisy_image.shape[3],
        )
        if mask.shape != expected_mask_shape:
            raise ValueError(f"mask must have shape {expected_mask_shape}, got {tuple(mask.shape)}")
        if noisy_image.shape[-2] % 4 or noisy_image.shape[-1] % 4:
            raise ValueError("image height and width must be divisible by four")
        if timesteps.ndim != 1 or timesteps.shape[0] != noisy_image.shape[0]:
            raise ValueError("timesteps must contain one value per batch item")

        time_embedding = self.time_mlp(
            _time_embedding(timesteps, self.time_mlp[0].in_features)
        )
        hidden0 = self.full_resolution(
            self.input_conv(torch.cat((noisy_image, condition_image, mask), dim=1)),
            time_embedding,
        )
        hidden1 = self.half_resolution(self.downsample1(hidden0), time_embedding)
        hidden2 = self.low_resolution(self.downsample2(hidden1), time_embedding)
        hidden2 = self.middle(hidden2, time_embedding)

        up1 = F.interpolate(hidden2, size=hidden1.shape[-2:], mode="nearest")
        up1 = self.merge1(
            torch.cat((self.upsample1(up1), hidden1), dim=1), time_embedding
        )
        up2 = F.interpolate(up1, size=hidden0.shape[-2:], mode="nearest")
        up2 = self.merge2(
            torch.cat((self.upsample2(up2), hidden0), dim=1), time_embedding
        )
        return self.output_conv(F.silu(self.output_norm(up2)))
