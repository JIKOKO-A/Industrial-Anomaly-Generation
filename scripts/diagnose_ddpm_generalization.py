"""Train on healthy-image splits and compare raw versus EMA held-out samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import ConcatDataset, DataLoader, Subset

from industryguard.data import MvtecADDataset, split_indices
from industryguard.diffusion import GaussianDiffusion
from industryguard.models import ConditionalUNet
from industryguard.synthesis import SyntheticDefectDataset, SyntheticDefectTransform
from industryguard.utils import ModelEMA


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument(
        "--synthetic-style",
        choices=("baseline", "structured"),
        default="baseline",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-samples", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sampling-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--initialize-checkpoint",
        type=Path,
        help="initialize weights from a prior run; optimizer state is not restored",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ddpm_generalization"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if not args.categories:
        parser.error("at least one category is required")
    if len(set(args.categories)) != len(args.categories):
        parser.error("categories must not contain duplicates")
    if not 0 <= args.validation_fraction < 1:
        parser.error("validation-fraction must be in [0, 1)")
    if args.validation_samples < 0 or args.batch_size <= 0 or args.steps <= 0:
        parser.error("validation-samples must be non-negative, batch-size and steps positive")
    if args.image_size <= 0 or args.image_size % 4:
        parser.error("image-size must be positive and divisible by four")
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base-channels must be a positive multiple of 8")
    if args.timesteps < 2 or not 1 <= args.sampling_steps <= args.timesteps:
        parser.error("timesteps must be at least 2 and sampling-steps within its range")
    if (
        args.learning_rate <= 0
        or not 0 <= args.ema_decay < 1
        or args.log_every <= 0
        or args.seed < 0
    ):
        parser.error(
            "learning-rate and log-every must be positive, ema-decay in [0, 1), "
            "and seed non-negative"
        )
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
    rows: list[tuple[str, Tensor, Tensor, Tensor, Tensor, Tensor]],
) -> None:
    if not rows:
        preview = Image.new("RGB", (512, 96), color="black")
        draw = ImageDraw.Draw(preview)
        draw.text((12, 12), "Full-data training mode: no held-out training split", fill="white")
        preview.save(path)
        return
    image_size = rows[0][1].shape[-1]
    row_height = image_size + 24
    preview = Image.new("RGB", (image_size * 5, row_height * len(rows)), color="black")
    draw = ImageDraw.Draw(preview)

    for row_index, (title, condition, mask, target, raw, ema) in enumerate(rows):
        y_offset = row_index * row_height
        mask_image = Image.fromarray(
            (mask[0].detach().cpu().numpy() * 255).astype(np.uint8),
            mode="L",
        ).convert("RGB")
        panels = (
            ("Healthy", _to_rgb_image(condition)),
            ("Mask", mask_image),
            ("Synthetic target", _to_rgb_image(target)),
            ("Raw DDPM", _to_rgb_image(raw)),
            ("EMA DDPM", _to_rgb_image(ema)),
        )
        for panel_index, (panel_title, panel) in enumerate(panels):
            x_offset = panel_index * image_size
            preview.paste(panel, (x_offset, y_offset + 24))
            draw.text((x_offset + 4, y_offset + 5), panel_title, fill="white")
        draw.text((4, y_offset + row_height - 13), title, fill="white")

    preview.save(path)


def main() -> None:
    args = _parse_args()
    device = _get_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    initial_checkpoint = None
    initial_step = 0
    if args.initialize_checkpoint is not None:
        initial_checkpoint = torch.load(
            args.initialize_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        expected_configuration = {
            "categories": args.categories,
            "image_size": args.image_size,
            "base_channels": args.base_channels,
            "timesteps": args.timesteps,
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "synthetic_style": args.synthetic_style,
            "full_training": args.validation_fraction == 0,
            "full_training": args.validation_fraction == 0,
        }
        for key, expected_value in expected_configuration.items():
            checkpoint_value = initial_checkpoint.get(
                key,
                "baseline" if key == "synthetic_style" else None,
            )
            if checkpoint_value != expected_value:
                raise ValueError(
                    f"Checkpoint {key}={checkpoint_value!r} does not match "
                    f"requested value {expected_value!r}"
                )
        initial_step = int(initial_checkpoint["global_step"])
    training_seed = args.seed + initial_step

    training_datasets: list[SyntheticDefectDataset] = []
    validation_datasets: dict[str, tuple[SyntheticDefectDataset, list[int]]] = {}
    split_metadata: dict[str, dict[str, object]] = {}

    for category_index, category in enumerate(args.categories):
        healthy = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=args.image_size,
        )
        train_indices, validation_indices = split_indices(
            len(healthy),
            validation_fraction=args.validation_fraction,
            seed=args.seed + category_index,
        )
        transform = SyntheticDefectTransform(texture_style=args.synthetic_style)
        training_datasets.append(
            SyntheticDefectDataset(Subset(healthy, train_indices), transform=transform)
        )
        if args.validation_fraction == 0:
            validation_datasets[category] = (
                SyntheticDefectDataset(
                    Subset(healthy, train_indices),
                    transform=SyntheticDefectTransform(texture_style=args.synthetic_style),
                ),
                [],
            )
        else:
            validation_dataset = SyntheticDefectDataset(
                Subset(healthy, validation_indices),
                transform=SyntheticDefectTransform(texture_style=args.synthetic_style),
            )
            sample_count = min(args.validation_samples, len(validation_dataset))
            validation_datasets[category] = (
                validation_dataset,
                list(range(sample_count)),
            )
        split_metadata[category] = {
            "healthy_images": len(healthy),
            "train_count": len(train_indices),
            "validation_count": len(validation_indices),
            "train_indices": train_indices,
            "validation_indices": validation_indices,
        }

    combined_training_data = ConcatDataset(training_datasets)
    loader = DataLoader(
        combined_training_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(training_seed),
    )
    if not len(loader):
        raise ValueError("Training split must contain at least one full batch")

    model = ConditionalUNet(base_channels=args.base_channels).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps).to(device)
    if initial_checkpoint is not None:
        model.load_state_dict(initial_checkpoint["model_state_dict"])
        diffusion.load_state_dict(initial_checkpoint["diffusion_state_dict"])
        torch.manual_seed(training_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(training_seed)
    ema = ModelEMA(model, decay=args.ema_decay)
    if initial_checkpoint is not None:
        ema_state = initial_checkpoint.get("ema_model_state_dict")
        if ema_state is not None:
            ema.model.load_state_dict(ema_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    losses: list[float] = []
    batches = iter(loader)

    model.train()
    for step in range(1, args.steps + 1):
        global_step = initial_step + step
        try:
            batch = next(batches)
        except StopIteration:
            batches = iter(loader)
            batch = next(batches)
        target = cast(Tensor, batch["target"]).to(device, non_blocking=True)
        condition = cast(Tensor, batch["condition"]).to(device, non_blocking=True)
        mask = cast(Tensor, batch["mask"]).to(device, non_blocking=True)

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
        ema.update(model)
        loss_value = loss.detach().float().item()
        losses.append(loss_value)
        if step == 1 or step % args.log_every == 0:
            print(f"step={global_step} loss={loss_value:.6f}")

    model.eval()
    ema.model.eval()
    preview_rows: list[tuple[str, Tensor, Tensor, Tensor, Tensor, Tensor]] = []
    sample_metrics: list[dict[str, object]] = []
    for category_index, (category, (validation_dataset, indices)) in enumerate(
        validation_datasets.items()
    ):
        for sample_index in indices:
            sample_seed = args.seed + 10_000 + category_index * 1_000 + sample_index
            torch.manual_seed(sample_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sample_seed)
            pair = validation_dataset[sample_index]
            condition = cast(Tensor, pair["condition"]).unsqueeze(0).to(device)
            target = cast(Tensor, pair["target"]).unsqueeze(0).to(device)
            mask = cast(Tensor, pair["mask"]).unsqueeze(0).to(device)
            sample_noise_seed = sample_seed + 500_000
            torch.manual_seed(sample_noise_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sample_noise_seed)
            generated_raw = diffusion.sample(
                model,
                condition,
                mask,
                sampling_steps=args.sampling_steps,
            )
            torch.manual_seed(sample_noise_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sample_noise_seed)
            generated_ema = diffusion.sample(
                ema.model,
                condition,
                mask,
                sampling_steps=args.sampling_steps,
            )
            mask_area_fraction = mask.mean().item()
            masked_pixels = mask.expand_as(condition)
            masked_pixel_count = masked_pixels.sum().clamp_min(1)
            target_change = (
                ((target - condition).abs() * masked_pixels).sum() / masked_pixel_count
            ).item()
            raw_change = (
                ((generated_raw - condition).abs() * masked_pixels).sum()
                / masked_pixel_count
            ).item()
            ema_change = (
                ((generated_ema - condition).abs() * masked_pixels).sum()
                / masked_pixel_count
            ).item()
            raw_target_mae = (
                ((generated_raw - target).abs() * masked_pixels).sum()
                / masked_pixel_count
            ).item()
            ema_target_mae = (
                ((generated_ema - target).abs() * masked_pixels).sum()
                / masked_pixel_count
            ).item()
            outside_max_error = max(
                (((generated_raw - condition).abs()) * (1 - mask)).max().item(),
                (((generated_ema - condition).abs()) * (1 - mask)).max().item(),
            )
            image_path = str(pair["image_path"])
            donor_path = str(pair["texture_source_path"])
            preview_rows.append(
                (
                    f"{category} | {Path(image_path).name}",
                    condition[0].cpu(),
                    mask[0].cpu(),
                    target[0].cpu(),
                    generated_raw[0].cpu(),
                    generated_ema[0].cpu(),
                )
            )
            sample_metrics.append(
                {
                    "category": category,
                    "image_path": image_path,
                    "donor_path": donor_path,
                    "mask_area_fraction": mask_area_fraction,
                    "target_masked_mean_change_from_condition": target_change,
                    "raw_masked_mean_change_from_condition": raw_change,
                    "ema_masked_mean_change_from_condition": ema_change,
                    "raw_masked_mae_to_synthetic_target": raw_target_mae,
                    "ema_masked_mae_to_synthetic_target": ema_target_mae,
                    "intact_region_max_error": outside_max_error,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = args.output_dir / "heldout_samples.png"
    split_path = args.output_dir / "data_split.json"
    checkpoint_path = args.output_dir / "conditional_ddpm.pt"
    metrics_path = args.output_dir / "metrics.json"
    _save_preview(preview_path, preview_rows)
    split_path.write_text(json.dumps(split_metadata, indent=2) + "\n", encoding="utf-8")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "ema_model_state_dict": ema.model.state_dict(),
            "ema_decay": ema.decay,
            "ema_updates": ema.updates,
            "diffusion_state_dict": diffusion.state_dict(),
            "categories": args.categories,
            "image_size": args.image_size,
            "base_channels": args.base_channels,
            "timesteps": args.timesteps,
            "global_step": initial_step + args.steps,
            "loss": losses[-1],
            "seed": args.seed,
            "validation_fraction": args.validation_fraction,
            "synthetic_style": args.synthetic_style,
            "full_training": args.validation_fraction == 0,
        },
        checkpoint_path,
    )
    metrics = {
        "categories": args.categories,
        "steps_this_run": args.steps,
        "total_steps": initial_step + args.steps,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "synthetic_style": args.synthetic_style,
        "first_50_step_mean_loss": float(np.mean(losses[: min(50, len(losses))])),
        "last_50_step_mean_loss": float(np.mean(losses[-min(50, len(losses)) :])),
        "ema_decay": ema.decay,
        "ema_updates": ema.updates,
        "raw_mean_masked_mae_to_synthetic_target": (
            float(
                np.mean([item["raw_masked_mae_to_synthetic_target"] for item in sample_metrics])
            )
            if sample_metrics
            else None
        ),
        "ema_mean_masked_mae_to_synthetic_target": (
            float(
                np.mean([item["ema_masked_mae_to_synthetic_target"] for item in sample_metrics])
            )
            if sample_metrics
            else None
        ),
        "raw_mean_masked_change_from_condition": (
            float(
                np.mean([item["raw_masked_mean_change_from_condition"] for item in sample_metrics])
            )
            if sample_metrics
            else None
        ),
        "ema_mean_masked_change_from_condition": (
            float(
                np.mean([item["ema_masked_mean_change_from_condition"] for item in sample_metrics])
            )
            if sample_metrics
            else None
        ),
        "max_intact_region_error": (
            max(float(item["intact_region_max_error"]) for item in sample_metrics)
            if sample_metrics
            else None
        ),
        "samples": sample_metrics,
        "preview": str(preview_path),
        "split": str(split_path),
        "checkpoint": str(checkpoint_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
