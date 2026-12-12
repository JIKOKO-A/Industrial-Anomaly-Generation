"""Overfit the conditional DDPM to one fixed synthetic MVTec training pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from industryguard.data import MvtecADDataset
from industryguard.diffusion import GaussianDiffusion
from industryguard.models import ConditionalUNet
from industryguard.synthesis import SyntheticDefectDataset, SyntheticDefectTransform


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--category", default="bottle")
    parser.add_argument(
        "--synthetic-style",
        choices=("baseline", "structured"),
        default="baseline",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ddpm_diagnostics"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.index < 0:
        parser.error("index must be non-negative")
    if args.image_size <= 0 or args.image_size % 4:
        parser.error("image-size must be positive and divisible by four")
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base-channels must be a positive multiple of 8")
    if args.timesteps < 2 or args.steps <= 0:
        parser.error("steps must be positive and timesteps must be at least 2")
    if not 1 <= args.sampling_steps <= args.timesteps:
        parser.error("sampling-steps must be between 1 and timesteps")
    if args.learning_rate <= 0 or args.log_every <= 0:
        parser.error("learning-rate and log-every must be positive")
    return args


def _get_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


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
    condition: Tensor,
    mask: Tensor,
    target: Tensor,
    generated: Tensor,
) -> None:
    size = condition.shape[-1]
    mask_image = Image.fromarray(
        (mask[0].detach().cpu().numpy() * 255).astype(np.uint8),
        mode="L",
    ).convert("RGB")
    panels = (
        ("Healthy", _to_rgb_image(condition)),
        ("Mask", mask_image),
        ("Synthetic target", _to_rgb_image(target)),
        ("DDPM overfit", _to_rgb_image(generated)),
    )
    preview = Image.new("RGB", (size * len(panels), size + 24), color="black")
    draw = ImageDraw.Draw(preview)
    for panel_index, (title, panel) in enumerate(panels):
        x_offset = panel_index * size
        preview.paste(panel, (x_offset, 24))
        draw.text((x_offset + 4, 5), title, fill="white")
    preview.save(path)


def main() -> None:
    args = _parse_args()
    device = _get_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    healthy_data = MvtecADDataset(
        root=args.data_root,
        split="train",
        categories=[args.category],
        image_size=args.image_size,
    )
    if args.index >= len(healthy_data):
        raise IndexError(
            f"Index {args.index} is outside {args.category}'s training set "
            f"of {len(healthy_data)} images"
        )
    paired_data = SyntheticDefectDataset(
        healthy_data,
        transform=SyntheticDefectTransform(texture_style=args.synthetic_style),
    )
    pair = paired_data[args.index]
    condition = cast(Tensor, pair["condition"]).unsqueeze(0).to(device)
    target = cast(Tensor, pair["target"]).unsqueeze(0).to(device)
    mask = cast(Tensor, pair["mask"]).unsqueeze(0).to(device)

    model = ConditionalUNet(base_channels=args.base_channels).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses: list[float] = []

    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            loss = diffusion.training_loss(model, target, condition, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        loss_value = loss.detach().float().item()
        losses.append(loss_value)
        if step == 1 or step % args.log_every == 0:
            print(f"step={step} loss={loss_value:.6f}")

    model.eval()
    generated = diffusion.sample(
        model,
        condition,
        mask,
        sampling_steps=args.sampling_steps,
    )
    expanded_mask = mask.expand_as(target)
    masked_mae = (
        ((generated - target).abs() * expanded_mask).sum()
        / expanded_mask.sum().clamp_min(1)
    ).item()
    intact_max_error = (
        ((generated - condition).abs() * (1 - mask)).max().item()
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.output_dir / f"{args.category}_one_pair_overfit.png"
    checkpoint_path = args.output_dir / f"{args.category}_one_pair_overfit.pt"
    metrics_path = args.output_dir / f"{args.category}_one_pair_metrics.json"
    _save_preview(preview_path, condition[0], mask[0], target[0], generated[0])
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "diffusion_state_dict": diffusion.state_dict(),
            "categories": [args.category],
            "image_size": args.image_size,
            "base_channels": args.base_channels,
            "timesteps": args.timesteps,
            "synthetic_style": args.synthetic_style,
            "global_step": args.steps,
            "loss": losses[-1],
            "seed": args.seed,
        },
        checkpoint_path,
    )
    metrics = {
        "category": args.category,
        "synthetic_style": args.synthetic_style,
        "index": args.index,
        "steps": args.steps,
        "seed": args.seed,
        "first_50_step_mean_loss": float(np.mean(losses[: min(50, len(losses))])),
        "last_50_step_mean_loss": float(np.mean(losses[-min(50, len(losses)) :])),
        "final_masked_mae": masked_mae,
        "intact_region_max_error": intact_max_error,
        "preview": str(preview_path),
        "checkpoint": str(checkpoint_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
