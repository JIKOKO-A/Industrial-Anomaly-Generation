"""PyTorch dataset for the original MVTec AD directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

ImageSize: TypeAlias = int | tuple[int, int]

MVTEC_AD_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class _Sample:
    image_path: Path
    mask_path: Path | None
    category: str
    defect_type: str
    label: int


class MvtecADDataset(Dataset[dict[str, str | int | Tensor]]):
    """Load healthy training images or labeled test images from MVTec AD.

    Images are returned as RGB float tensors in ``[0, 1]`` with shape
    ``(3, height, width)``. Masks are binary float tensors with shape
    ``(1, height, width)``. Healthy samples receive an all-zero mask.

    The training split intentionally indexes only ``train/good``. Test images
    and their masks are loaded only when ``split="test"`` is requested.
    """

    def __init__(
        self,
        root: str | Path = "data/raw/mvtec_ad",
        split: str = "train",
        categories: tuple[str, ...] | list[str] | None = None,
        image_size: ImageSize = 128,
    ) -> None:
        self.root = Path(root)
        if split not in {"train", "test"}:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        self.split = split
        self.image_size = self._normalize_image_size(image_size)

        if not self.root.is_dir():
            raise FileNotFoundError(f"MVTec AD root directory not found: {self.root}")

        if categories is None:
            selected_categories = tuple(
                category
                for category in MVTEC_AD_CATEGORIES
                if (self.root / category).is_dir()
            )
            if not selected_categories:
                raise FileNotFoundError(
                    f"No MVTec AD category directories found under {self.root}"
                )
        else:
            selected_categories = tuple(categories)
            if not selected_categories:
                raise ValueError("categories must contain at least one category")
            if len(set(selected_categories)) != len(selected_categories):
                raise ValueError("categories must not contain duplicates")

        invalid_categories = sorted(set(selected_categories) - set(MVTEC_AD_CATEGORIES))
        if invalid_categories:
            raise ValueError(f"Unknown MVTec AD categories: {invalid_categories}")

        missing_categories = [
            category
            for category in selected_categories
            if not (self.root / category).is_dir()
        ]
        if missing_categories:
            raise FileNotFoundError(
                f"Category directories not found under {self.root}: {missing_categories}"
            )

        self.categories = selected_categories
        self.samples = self._index_samples()

    @staticmethod
    def _normalize_image_size(image_size: ImageSize) -> tuple[int, int]:
        if isinstance(image_size, int):
            height, width = image_size, image_size
        else:
            if len(image_size) != 2:
                raise ValueError("image_size must be an int or a (height, width) pair")
            height, width = image_size
        if height <= 0 or width <= 0:
            raise ValueError(f"image_size values must be positive, got {image_size}")
        return height, width

    def _image_files(self, directory: Path) -> list[Path]:
        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )

    def _find_mask(self, category: str, defect_type: str, image_path: Path) -> Path:
        mask_directory = self.root / category / "ground_truth" / defect_type
        for suffix in _IMAGE_SUFFIXES:
            candidate = mask_directory / f"{image_path.stem}_mask{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No ground-truth mask found for {image_path} under {mask_directory}; "
            f"expected a filename like {image_path.stem}_mask.png"
        )

    def _index_samples(self) -> list[_Sample]:
        samples: list[_Sample] = []
        for category in self.categories:
            split_directory = self.root / category / self.split
            if not split_directory.is_dir():
                raise FileNotFoundError(f"Split directory not found: {split_directory}")

            if self.split == "train":
                healthy_directory = split_directory / "good"
                if not healthy_directory.is_dir():
                    raise FileNotFoundError(
                        f"Healthy training directory not found: {healthy_directory}"
                    )
                samples.extend(
                    _Sample(path, None, category, "good", 0)
                    for path in self._image_files(healthy_directory)
                )
                continue

            defect_directories = sorted(
                path for path in split_directory.iterdir() if path.is_dir()
            )
            for defect_directory in defect_directories:
                defect_type = defect_directory.name
                label = int(defect_type != "good")
                for image_path in self._image_files(defect_directory):
                    mask_path = (
                        self._find_mask(category, defect_type, image_path)
                        if label
                        else None
                    )
                    samples.append(
                        _Sample(image_path, mask_path, category, defect_type, label)
                    )

        if not samples:
            raise FileNotFoundError(
                f"No supported images found for split {self.split!r} in {self.root}"
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, str | int | Tensor]:
        sample = self.samples[index]
        height, width = self.image_size

        with Image.open(sample.image_path) as source:
            image = source.convert("RGB").resize(
                (width, height), resample=Image.Resampling.BILINEAR
            )
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()

        if sample.mask_path is None:
            mask_tensor = torch.zeros((1, height, width), dtype=torch.float32)
        else:
            with Image.open(sample.mask_path) as source:
                mask = source.convert("L").resize(
                    (width, height), resample=Image.Resampling.NEAREST
                )
            mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": sample.label,
            "category": sample.category,
            "defect_type": sample.defect_type,
            "image_path": str(sample.image_path),
        }
