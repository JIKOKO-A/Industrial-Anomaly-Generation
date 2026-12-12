"""Sample localized defects from a trained conditional DDPM checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from industryguard.data import MvtecADDataset
from industryguard.diffusion import GaussianDiffusion
from industryguard.models import ConditionalUNet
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--weights", choices=("ema", "raw"), default="ema")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ddpm_samples"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def _get_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def main() -> None:
    args = _parse_args()
    if args.index < 0 or args.sampling_steps <= 0:
        raise ValueError("index must be non-negative and sampling-steps must be positive")
    device = _get_device(args.device)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    categories = args.categories or checkpoint["categories"]
    model = ConditionalUNet(base_channels=checkpoint["base_channels"]).to(device)
    model_state_key = (
        "ema_model_state_dict" if args.weights == "ema" else "model_state_dict"
    )
    if model_state_key not in checkpoint:
        raise ValueError(
            f"Checkpoint has no {args.weights} weights; use --weights raw for older checkpoints"
        )
    model.load_state_dict(checkpoint[model_state_key])
    model.eval()
    diffusion = GaussianDiffusion(timesteps=checkpoint["timesteps"]).to(device)
    diffusion.load_state_dict(checkpoint["diffusion_state_dict"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for category in categories:
        healthy = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=checkpoint["image_size"],
        )
        if args.index >= len(healthy):
            raise IndexError(
                f"Index {args.index} is outside {category}'s training set of {len(healthy)} images"
            )
        sample = SyntheticDefectDataset(healthy)[args.index]
        condition = cast(Tensor, sample["condition"]).unsqueeze(0).to(device)
        mask = cast(Tensor, sample["mask"]).unsqueeze(0).to(device)
        synthetic_target = cast(Tensor, sample["target"])
        generated = diffusion.sample(
            model,
            condition,
            mask,
            sampling_steps=args.sampling_steps,
        )[0]

        condition_image = _to_rgb_image(condition[0])
        target_image = _to_rgb_image(synthetic_target)
        generated_image = _to_rgb_image(generated)
        mask_image = (
            Image.fromarray(
                (mask[0, 0].cpu().numpy() * 255).astype(np.uint8),
                mode="L",
            )
            .convert("RGB")
        )
        panel_width, panel_height = checkpoint["image_size"], checkpoint["image_size"] + 24
        preview = Image.new("RGB", (panel_width * 4, panel_height), color="black")
        draw = ImageDraw.Draw(preview)
        for panel_index, (title, panel) in enumerate(
            (
                ("Healthy", condition_image),
                ("Mask", mask_image),
                ("Synthetic target", target_image),
                ("DDPM", generated_image),
            )
        ):
            x_offset = panel_index * panel_width
            preview.paste(panel, (x_offset, 24))
            draw.text((x_offset + 4, 5), title, fill="white")

        output_path = args.output_dir / f"{category}.png"
        preview.save(output_path)
        print(f"Saved {category} DDPM sample to {output_path}")


if __name__ == "__main__":
    main()
