"""Save healthy/mask/synthetic examples for visual inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from industryguard.data import MvtecADDataset
from industryguard.synthesis import SyntheticDefectDataset


def _to_rgb_image(tensor: Tensor) -> Image.Image:
    array = (
        tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .clamp(0, 1)
        .mul(255)
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(array, mode="RGB")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic_samples"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.index < 0 or args.image_size <= 0:
        raise ValueError("index must be non-negative and image-size must be positive")
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for category in args.categories:
        healthy = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=args.image_size,
        )
        if args.index >= len(healthy):
            raise IndexError(
                f"Index {args.index} is outside {category}'s training set of {len(healthy)} images"
            )
        sample = SyntheticDefectDataset(healthy)[args.index]
        condition = sample["condition"]
        target = sample["target"]
        mask = sample["mask"]
        if not all(isinstance(value, Tensor) for value in (condition, target, mask)):
            raise TypeError("Synthetic dataset returned an invalid image/mask sample")

        mask_array = mask.squeeze(0).cpu().numpy()
        mask_image = Image.fromarray((mask_array * 255).astype(np.uint8), mode="L").convert("RGB")
        panel_width, panel_height = args.image_size, args.image_size + 24
        preview = Image.new("RGB", (panel_width * 3, panel_height), color="black")
        draw = ImageDraw.Draw(preview)
        panels = (
            ("Healthy", _to_rgb_image(condition)),
            ("Mask", mask_image),
            ("Synthetic", _to_rgb_image(target)),
        )
        for panel_index, (title, panel) in enumerate(panels):
            x_offset = panel_index * panel_width
            preview.paste(panel, (x_offset, 24))
            draw.text((x_offset + 4, 5), title, fill="white")

        output_path = args.output_dir / f"{category}.png"
        preview.save(output_path)
        print(f"Saved {category} example to {output_path}")


if __name__ == "__main__":
    main()
