"""Procedural localized defects for conditional-generation training pairs."""

from __future__ import annotations

import math
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

Sample: TypeAlias = dict[str, str | int | Tensor]
TextureStyle: TypeAlias = Literal["baseline", "structured"]


class SyntheticDefectTransform:
    """Create a localized donor-texture defect while preserving outside pixels."""

    def __init__(
        self,
        min_area: float = 0.02,
        max_area: float = 0.15,
        texture_style: TextureStyle = "baseline",
    ) -> None:
        if not 0 < min_area < max_area < 1:
            raise ValueError("area fractions must satisfy 0 < min_area < max_area < 1")
        if texture_style not in {"baseline", "structured"}:
            raise ValueError("texture_style must be 'baseline' or 'structured'")
        self.min_area = min_area
        self.max_area = max_area
        self.texture_style = texture_style

    def _make_mask(self, height: int, width: int, device: torch.device) -> Tensor:
        def random_scalar() -> float:
            return torch.rand((), device=device).item()

        area_fraction = self.min_area + random_scalar() * (self.max_area - self.min_area)
        pixel_count = max(1, round(area_fraction * height * width))

        shape_choice = random_scalar()
        if shape_choice < 0.25:
            aspect_ratio = 3.0 + random_scalar() * 3.0
        elif shape_choice < 0.5:
            aspect_ratio = 1.0 / (3.0 + random_scalar() * 3.0)
        else:
            aspect_ratio = 0.5 + random_scalar() * 1.5

        radius = math.sqrt(area_fraction * height * width / math.pi)
        radius_x = max(1.0, radius * aspect_ratio**0.5)
        radius_y = max(1.0, radius / aspect_ratio**0.5)
        center_x = (0.2 + random_scalar() * 0.6) * (width - 1)
        center_y = (0.2 + random_scalar() * 0.6) * (height - 1)
        angle = random_scalar() * math.pi
        cosine, sine = math.cos(angle), math.sin(angle)

        y_coordinates, x_coordinates = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        x_offset = x_coordinates - center_x
        y_offset = y_coordinates - center_y
        rotated_x = cosine * x_offset + sine * y_offset
        rotated_y = -sine * x_offset + cosine * y_offset
        distance = torch.sqrt((rotated_x / radius_x) ** 2 + (rotated_y / radius_y) ** 2)

        coarse_noise = torch.rand(
            (1, 1, max(2, height // 16), max(2, width // 16)), device=device
        )
        irregularity = F.interpolate(
            coarse_noise, size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
        shape_score = distance + (irregularity - 0.5) * 0.24
        selected = torch.topk(-shape_score.flatten(), pixel_count, sorted=False).indices
        mask = torch.zeros(height * width, dtype=torch.bool, device=device)
        mask[selected] = True
        return mask.reshape(1, height, width)

    @staticmethod
    def _make_texture(
        image: Tensor,
        texture_source: Tensor | None = None,
        texture_style: TextureStyle = "baseline",
    ) -> Tensor:
        _, height, width = image.shape
        device = image.device
        if texture_source is not None:
            if texture_source.ndim != 3 or texture_source.shape[0] != 3:
                raise ValueError("texture_source must have shape (3, height, width)")
            if not texture_source.is_floating_point():
                raise TypeError("texture_source must be a floating-point tensor")
            source = texture_source.to(device=device, dtype=image.dtype)
            if source.shape[-2:] != (height, width):
                source = F.interpolate(
                    source.unsqueeze(0),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )[0]
            if torch.rand((), device=device).item() < 0.5:
                source = torch.flip(source, dims=(-1,))
            if torch.rand((), device=device).item() < 0.5:
                source = torch.flip(source, dims=(-2,))

            if texture_style == "structured":
                coarse_noise = torch.rand(
                    (1, 1, max(2, height // 24), max(2, width // 24)),
                    device=device,
                    dtype=image.dtype,
                )
                coarse_variation = F.interpolate(
                    coarse_noise,
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                contrast = 0.95 + torch.rand((), device=device, dtype=image.dtype) * 0.1
                brightness = (
                    0.08 + torch.rand((), device=device, dtype=image.dtype) * 0.08
                )
                grain = torch.randn(
                    (1, height, width), device=device, dtype=image.dtype
                ) * 0.003
                return (
                    source * contrast
                    + brightness
                    + (coarse_variation - 0.5) * 0.12
                    + grain
                ).clamp(0, 1)

            coarse_noise = torch.rand(
                (1, 3, max(2, height // 12), max(2, width // 12)),
                device=device,
                dtype=image.dtype,
            )
            coarse_variation = F.interpolate(
                coarse_noise,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0]
            contrast = 0.8 + torch.rand((), device=device, dtype=image.dtype) * 0.4
            brightness = (
                torch.rand((3, 1, 1), device=device, dtype=image.dtype) - 0.5
            ) * 0.2
            grain = torch.randn_like(image) * 0.025
            return (
                source * contrast
                + brightness
                + (coarse_variation - 0.5) * 0.2
                + grain
            ).clamp(0, 1)

        coarse_noise = torch.rand(
            (1, 3, max(2, height // 12), max(2, width // 12)),
            device=device,
            dtype=image.dtype,
        )
        coarse_texture = F.interpolate(
            coarse_noise,
            size=(height, width),
            mode="bicubic",
            align_corners=False,
        )[0]
        palette = torch.rand((3, 1, 1), device=device, dtype=image.dtype)
        grain = torch.rand_like(image)
        return (0.55 * coarse_texture + 0.3 * palette + 0.15 * grain).clamp(0, 1)

    def __call__(
        self,
        image: Tensor,
        texture_source: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"image must have shape (3, height, width), got {tuple(image.shape)}")
        _, height, width = image.shape
        if height < 2 or width < 2:
            raise ValueError("image height and width must both be at least 2")
        if not image.is_floating_point():
            raise TypeError("image must be a floating-point tensor in [0, 1]")

        if texture_source is not None and (
            texture_source.ndim != 3 or texture_source.shape[0] != 3
        ):
            raise ValueError(
                "texture_source must have shape (3, height, width), "
                f"got {tuple(texture_source.shape)}"
            )
        mask = self._make_mask(height, width, image.device)
        texture = self._make_texture(image, texture_source, self.texture_style)
        if self.texture_style == "structured":
            alpha = F.avg_pool2d(
                mask.unsqueeze(0).to(image.dtype), 9, stride=1, padding=4
            )[0]
            opacity = 0.85
        else:
            alpha = F.avg_pool2d(
                mask.unsqueeze(0).to(image.dtype), 5, stride=1, padding=2
            )[0]
            opacity = 0.65 + torch.rand((), device=image.device, dtype=image.dtype) * 0.3
        alpha = alpha * mask
        blended = (image * (1 - alpha * opacity) + texture * alpha * opacity).clamp(0, 1)
        target = torch.where(mask.expand_as(image), blended, image)
        return target, mask.to(image.dtype)


class SyntheticDefectDataset(Dataset[Sample]):
    """Wrap healthy images as condition/target/mask pairs for generator training."""

    def __init__(
        self,
        healthy_dataset: Dataset[Sample],
        transform: SyntheticDefectTransform | None = None,
    ) -> None:
        self.healthy_dataset = healthy_dataset
        self.transform = transform or SyntheticDefectTransform()

    def __len__(self) -> int:
        return len(self.healthy_dataset)

    def __getitem__(self, index: int) -> Sample:
        source = self.healthy_dataset[index]
        condition = source.get("image")
        if not isinstance(condition, Tensor):
            raise TypeError("Healthy dataset samples must contain an image tensor")

        donor_index = index
        if len(self.healthy_dataset) > 1:
            offset = torch.randint(1, len(self.healthy_dataset), ()).item()
            donor_index = (index + offset) % len(self.healthy_dataset)
        texture_sample = self.healthy_dataset[donor_index]
        texture_source = texture_sample.get("image")
        if not isinstance(texture_source, Tensor):
            raise TypeError("Texture source samples must contain an image tensor")

        target, mask = self.transform(condition, texture_source)
        category = source.get("category", "")
        image_path = source.get("image_path", "")
        texture_source_path = texture_sample.get("image_path", "")
        return {
            "condition": condition,
            "target": target,
            "mask": mask,
            "label": 1,
            "category": str(category),
            "defect_type": "synthetic",
            "image_path": str(image_path),
            "texture_source_path": str(texture_source_path),
        }
