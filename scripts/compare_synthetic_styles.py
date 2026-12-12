"""Compare baseline and structured synthetic targets on held-out healthy images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Subset

from industryguard.data import MvtecADDataset
from industryguard.synthesis import SyntheticDefectDataset, SyntheticDefectTransform


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument("--samples-per-category", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/synthetic_style_comparison"),
    )
    args = parser.parse_args()
    if not args.categories or len(set(args.categories)) != len(args.categories):
        parser.error("categories must be non-empty and contain no duplicates")
    if args.samples_per_category <= 0 or args.image_size <= 0 or args.seed < 0:
        parser.error("samples-per-category and image-size must be positive; seed non-negative")
    return args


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


def _save_preview(
    path: Path,
    rows: list[tuple[str, Tensor, Tensor, Tensor, Tensor]],
) -> None:
    image_size = rows[0][1].shape[-1]
    row_height = image_size + 24
    preview = Image.new("RGB", (image_size * 4, row_height * len(rows)), color="black")
    draw = ImageDraw.Draw(preview)
    for row_index, (title, condition, mask, baseline, structured) in enumerate(rows):
        y_offset = row_index * row_height
        mask_image = Image.fromarray(
            (mask[0].detach().cpu().numpy() * 255).astype(np.uint8),
            mode="L",
        ).convert("RGB")
        panels = (
            ("Healthy", _to_rgb_image(condition)),
            ("Mask", mask_image),
            ("Baseline", _to_rgb_image(baseline)),
            ("Structured", _to_rgb_image(structured)),
        )
        for panel_index, (panel_title, panel) in enumerate(panels):
            x_offset = panel_index * image_size
            preview.paste(panel, (x_offset, y_offset + 24))
            draw.text((x_offset + 4, y_offset + 5), panel_title, fill="white")
        draw.text((4, y_offset + row_height - 13), title, fill="white")
    preview.save(path)


def main() -> None:
    args = _parse_args()
    if not args.split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {args.split_file}")
    split_metadata = json.loads(args.split_file.read_text(encoding="utf-8"))
    preview_rows: list[tuple[str, Tensor, Tensor, Tensor, Tensor]] = []
    sample_metrics: list[dict[str, object]] = []

    for category_index, category in enumerate(args.categories):
        if category not in split_metadata:
            raise ValueError(f"Category {category!r} is not present in {args.split_file}")
        healthy = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=args.image_size,
        )
        validation_indices = split_metadata[category]["validation_indices"]
        if len(healthy) != split_metadata[category]["healthy_images"]:
            raise ValueError(f"Dataset size for {category} does not match the saved split")
        validation_base = Subset(healthy, validation_indices)
        baseline_dataset = SyntheticDefectDataset(
            validation_base,
            transform=SyntheticDefectTransform(texture_style="baseline"),
        )
        structured_dataset = SyntheticDefectDataset(
            validation_base,
            transform=SyntheticDefectTransform(texture_style="structured"),
        )
        sample_count = min(args.samples_per_category, len(validation_base))

        for sample_index in range(sample_count):
            sample_seed = args.seed + 10_000 + category_index * 1_000 + sample_index
            torch.manual_seed(sample_seed)
            baseline = baseline_dataset[sample_index]
            torch.manual_seed(sample_seed)
            structured = structured_dataset[sample_index]

            if baseline["image_path"] != structured["image_path"]:
                raise RuntimeError("Style comparison did not use the same condition image")
            if baseline["texture_source_path"] != structured["texture_source_path"]:
                raise RuntimeError("Style comparison did not use the same donor image")
            condition = cast(Tensor, baseline["condition"])
            mask = cast(Tensor, baseline["mask"])
            baseline_target = cast(Tensor, baseline["target"])
            structured_target = cast(Tensor, structured["target"])
            if not torch.equal(mask, cast(Tensor, structured["mask"])):
                raise RuntimeError("Style comparison did not use the same mask")

            outside = (1 - mask).expand_as(condition)
            inside = mask.expand_as(condition)
            baseline_outside_error = (
                ((baseline_target - condition).abs() * outside).max().item()
            )
            structured_outside_error = (
                ((structured_target - condition).abs() * outside).max().item()
            )
            style_difference = (
                ((baseline_target - structured_target).abs() * inside).sum()
                / inside.sum().clamp_min(1)
            ).item()
            image_path = str(baseline["image_path"])
            preview_rows.append(
                (
                    f"{category} | {Path(image_path).name}",
                    condition,
                    mask,
                    baseline_target,
                    structured_target,
                )
            )
            sample_metrics.append(
                {
                    "category": category,
                    "image_path": image_path,
                    "donor_path": str(baseline["texture_source_path"]),
                    "mask_area_fraction": mask.mean().item(),
                    "baseline_outside_max_error": baseline_outside_error,
                    "structured_outside_max_error": structured_outside_error,
                    "masked_mean_style_difference": style_difference,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.output_dir / "synthetic_style_comparison.png"
    metrics_path = args.output_dir / "synthetic_style_metrics.json"
    _save_preview(preview_path, preview_rows)
    metrics = {
        "categories": args.categories,
        "samples_per_category": args.samples_per_category,
        "seed": args.seed,
        "samples": sample_metrics,
        "max_outside_error": max(
            max(
                float(item["baseline_outside_max_error"]),
                float(item["structured_outside_max_error"]),
            )
            for item in sample_metrics
        ),
        "preview": str(preview_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
