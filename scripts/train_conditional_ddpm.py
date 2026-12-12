"""Train the conditional DDPM on procedural MVTec healthy-image pairs."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from industryguard.data import MvtecADDataset
from industryguard.diffusion import GaussianDiffusion
from industryguard.models import ConditionalUNet
from industryguard.synthesis import SyntheticDefectDataset
from industryguard.utils import ModelEMA


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ddpm"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.image_size <= 0 or args.image_size % 4:
        parser.error("image-size must be positive and divisible by four")
    if args.batch_size <= 0 or args.steps <= 0 or args.timesteps < 2:
        parser.error("batch-size and steps must be positive; timesteps must be at least 2")
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base-channels must be a positive multiple of 8")
    if args.learning_rate <= 0 or args.log_every <= 0 or args.checkpoint_every <= 0:
        parser.error("learning-rate and logging/checkpoint intervals must be positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("ema-decay must be in [0, 1)")
    if args.num_workers < 0:
        parser.error("num-workers cannot be negative")
    return args


def _get_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _repeat_batches(loader: DataLoader) -> Iterator[dict[str, object]]:
    while True:
        yield from loader


def _save_checkpoint(
    path: Path,
    model: ConditionalUNet,
    ema: ModelEMA,
    diffusion: GaussianDiffusion,
    args: argparse.Namespace,
    step: int,
    loss: float,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "ema_model_state_dict": ema.model.state_dict(),
        "ema_decay": ema.decay,
        "ema_updates": ema.updates,
        "diffusion_state_dict": diffusion.state_dict(),
        "categories": args.categories,
        "image_size": args.image_size,
        "base_channels": args.base_channels,
        "timesteps": args.timesteps,
        "global_step": step,
        "loss": loss,
        "seed": args.seed,
    }
    torch.save(checkpoint, path)


def main() -> None:
    args = _parse_args()
    device = _get_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    healthy_data = MvtecADDataset(
        root=args.data_root,
        split="train",
        categories=args.categories,
        image_size=args.image_size,
    )
    paired_data = SyntheticDefectDataset(healthy_data)
    loader = DataLoader(
        paired_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    if len(loader) == 0:
        raise ValueError("Training dataset must contain at least one full batch")

    model = ConditionalUNet(base_channels=args.base_channels).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    diffusion = GaussianDiffusion(timesteps=args.timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches = _repeat_batches(loader)
    last_loss = float("nan")

    progress = tqdm(
        range(1, args.steps + 1),
        desc="Training conditional DDPM",
        mininterval=5,
    )
    for step in progress:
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
        last_loss = loss.detach().float().item()
        progress.set_postfix(loss=f"{last_loss:.4f}")

        if step % args.checkpoint_every == 0:
            checkpoint_path = args.output_dir / f"step_{step:06d}.pt"
            _save_checkpoint(
                checkpoint_path, model, ema, diffusion, args, step, last_loss
            )

        if step % args.log_every == 0 or step == 1:
            print(f"step={step} loss={last_loss:.6f}")

    final_path = args.output_dir / "conditional_ddpm.pt"
    _save_checkpoint(final_path, model, ema, diffusion, args, args.steps, last_loss)
    print(f"Saved checkpoint to {final_path}")


if __name__ == "__main__":
    main()
