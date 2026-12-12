"""Train synthetic-mask detectors and validate on held-out synthetic defects."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset, TensorDataset

from industryguard.data import MvtecADDataset, split_indices
from industryguard.detection import SyntheticAnomalyUNet
from industryguard.diffusion import GaussianDiffusion
from industryguard.evaluation.metrics import binary_auroc
from industryguard.models import ConditionalUNet
from industryguard.synthesis import SyntheticDefectDataset, SyntheticDefectTransform


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--generator-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--generator-weights",
        choices=("auto", "ema", "raw"),
        default="auto",
        help="use EMA weights when available, otherwise raw weights in auto mode",
    )
    parser.add_argument(
        "--padim-metrics",
        type=Path,
        default=Path("outputs/baseline/padim/metrics.json"),
    )
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument(
        "--synthetic-samples",
        default="64",
        help="number of synthetic pairs per category, or 'all'",
    )
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--sampling-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--detector-seed",
        type=int,
        help="detector initialization and minibatch seed; defaults to --seed",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/detection_experiment"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate the frozen experiment on the official test split",
    )
    args = parser.parse_args()

    if not args.categories or len(set(args.categories)) != len(args.categories):
        parser.error("categories must be non-empty and contain no duplicates")
    if (
        args.synthetic_samples != "all"
        and (not args.synthetic_samples.isdigit() or int(args.synthetic_samples) <= 0)
        or args.validation_samples < 0
        or args.epochs <= 0
        or args.batch_size <= 0
    ):
        parser.error(
            "synthetic-samples must be positive or 'all'; validation-samples "
            "must be non-negative; epochs and batch-size must be positive"
        )
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base-channels must be a positive multiple of 8")
    if args.sampling_steps <= 0 or args.learning_rate <= 0 or args.seed < 0:
        parser.error("sampling-steps and learning-rate must be positive; seed non-negative")
    if args.detector_seed is not None and args.detector_seed < 0:
        parser.error("detector-seed must be non-negative")
    if args.detector_seed is None:
        args.detector_seed = args.seed
    return args


def _get_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cpu")


def _select_generator_weights(
    checkpoint: dict[str, object],
    requested: str,
) -> tuple[Mapping[str, Tensor], str]:
    raw_state = checkpoint.get("model_state_dict")
    ema_state = checkpoint.get("ema_model_state_dict")
    if not isinstance(raw_state, Mapping):
        raise TypeError("Generator checkpoint does not contain valid raw model weights")
    if requested == "ema":
        if not isinstance(ema_state, Mapping):
            raise ValueError("EMA generator weights were requested but are absent from checkpoint")
        return ema_state, "ema"
    if requested == "raw":
        return raw_state, "raw"
    if requested == "auto":
        return (ema_state, "ema") if isinstance(ema_state, Mapping) else (raw_state, "raw")
    raise ValueError(f"Unknown generator weights selection: {requested}")


def _prepare_synthetic_pairs(
    healthy_data: MvtecADDataset,
    train_indices: list[int],
    sample_count: int,
    category_index: int,
    seed_offset: int,
    args: argparse.Namespace,
    generator: ConditionalUNet,
    diffusion: GaussianDiffusion,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if sample_count > len(train_indices):
        raise ValueError(
            f"Requested {sample_count} synthetic samples, but only "
            f"{len(train_indices)} training images are available for "
            f"{healthy_data.categories[0]}"
        )
    selection_generator = torch.Generator().manual_seed(
        args.seed + category_index + seed_offset
    )
    selected_positions = torch.randperm(
        len(train_indices), generator=selection_generator
    )[:sample_count].tolist()
    training_pairs = SyntheticDefectDataset(
        Subset(healthy_data, train_indices),
        transform=SyntheticDefectTransform(texture_style="structured"),
    )

    conditions: list[Tensor] = []
    masks: list[Tensor] = []
    procedural_targets: list[Tensor] = []
    generated_targets: list[Tensor] = []
    generator.eval()
    for pair_index, selected_position in enumerate(selected_positions):
        pair_seed = (
            args.seed + category_index * 100_000 + seed_offset + pair_index
        )
        torch.manual_seed(pair_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(pair_seed)
        pair = training_pairs[selected_position]
        condition = cast(Tensor, pair["condition"])
        target = cast(Tensor, pair["target"])
        mask = cast(Tensor, pair["mask"])

        torch.manual_seed(pair_seed + 500_000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(pair_seed + 500_000)
        with torch.inference_mode():
            generated = diffusion.sample(
                generator,
                condition.unsqueeze(0).to(device),
                mask.unsqueeze(0).to(device),
                sampling_steps=args.sampling_steps,
            )[0].cpu()

        conditions.append(condition)
        masks.append(mask)
        procedural_targets.append(target)
        generated_targets.append(generated)

    return (
        torch.stack(conditions),
        torch.stack(masks),
        torch.stack(procedural_targets),
        torch.stack(generated_targets),
    )


def _train_detector(
    images: Tensor,
    masks: Tensor,
    normal_images: Tensor,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
) -> tuple[SyntheticAnomalyUNet, float]:
    normal_masks = torch.zeros_like(normal_images[:, :1])
    training_data = TensorDataset(
        torch.cat((images, normal_images), dim=0),
        torch.cat((masks, normal_masks), dim=0),
    )
    loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=device.type == "cuda",
    )

    torch.manual_seed(seed)
    model = SyntheticAnomalyUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    positive = masks.sum()
    negative = masks.numel() - positive
    positive_weight = (negative / positive.clamp_min(1)).clamp(1, 20).to(device)
    last_loss = float("nan")

    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_losses: list[float] = []
        for batch_images, batch_masks in loader:
            batch_images = batch_images.to(device, non_blocking=True)
            batch_masks = batch_masks.to(device, non_blocking=True)
            logits = model(batch_images)
            binary_loss = F.binary_cross_entropy_with_logits(
                logits,
                batch_masks,
                pos_weight=positive_weight,
            )
            probabilities = logits.sigmoid()
            intersection = (probabilities * batch_masks).sum(dim=(1, 2, 3))
            dice_denominator = (
                probabilities.sum(dim=(1, 2, 3)) + batch_masks.sum(dim=(1, 2, 3))
            )
            dice_loss = 1 - ((2 * intersection + 1) / (dice_denominator + 1)).mean()
            loss = binary_loss + dice_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.detach().item())
        last_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"seed={seed} epoch={epoch}/{args.epochs} loss={last_loss:.5f}")

    model.eval()
    return model, last_loss


def _evaluate_detector(
    model: SyntheticAnomalyUNet,
    dataset: MvtecADDataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=device.type == "cuda")
    image_labels: list[Tensor] = []
    image_scores: list[Tensor] = []
    pixel_labels: list[Tensor] = []
    pixel_scores: list[Tensor] = []

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = cast(Tensor, batch["image"]).to(device, non_blocking=True)
            masks = cast(Tensor, batch["mask"])
            labels = cast(Tensor, batch["label"])
            anomaly_maps = model(images).sigmoid().cpu()
            image_scores.append(anomaly_maps.flatten(start_dim=1).amax(dim=1))
            image_labels.append(labels.cpu())
            pixel_scores.append(anomaly_maps.flatten())
            pixel_labels.append(masks.flatten())

    return {
        "image_auroc": binary_auroc(torch.cat(image_labels), torch.cat(image_scores)),
        "pixel_auroc": binary_auroc(torch.cat(pixel_labels), torch.cat(pixel_scores)),
    }


def _evaluate_synthetic_pairs(
    model: SyntheticAnomalyUNet,
    images: Tensor,
    masks: Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    loader = DataLoader(
        TensorDataset(images, masks),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    image_labels: list[Tensor] = []
    image_scores: list[Tensor] = []
    pixel_labels: list[Tensor] = []
    pixel_scores: list[Tensor] = []
    model.eval()
    with torch.inference_mode():
        for batch_images, batch_masks in loader:
            batch_images = batch_images.to(device, non_blocking=True)
            maps = model(batch_images).sigmoid().cpu()
            image_scores.append(maps.flatten(start_dim=1).amax(dim=1))
            image_labels.append(
                (batch_masks.flatten(start_dim=1).amax(dim=1) > 0).to(torch.int64)
            )
            pixel_scores.append(maps.flatten())
            pixel_labels.append(batch_masks.flatten())
    return {
        "image_auroc": binary_auroc(torch.cat(image_labels), torch.cat(image_scores)),
        "pixel_auroc": binary_auroc(torch.cat(pixel_labels), torch.cat(pixel_scores)),
    }


def main() -> None:
    args = _parse_args()
    device = _get_device(args.device)
    if not args.split_file.is_file():
        raise FileNotFoundError(f"Split file not found: {args.split_file}")
    if not args.generator_checkpoint.is_file():
        raise FileNotFoundError(f"Generator checkpoint not found: {args.generator_checkpoint}")
    if args.evaluate_test and not args.padim_metrics.is_file():
        raise FileNotFoundError(f"PaDiM metrics file not found: {args.padim_metrics}")

    split_metadata = json.loads(args.split_file.read_text(encoding="utf-8"))
    padim_reference = (
        json.loads(args.padim_metrics.read_text(encoding="utf-8"))
        if args.evaluate_test
        else None
    )
    checkpoint = torch.load(
        args.generator_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("synthetic_style") != "structured":
        raise ValueError("Generator checkpoint must use the structured synthetic style")
    if checkpoint.get("seed") != args.seed:
        raise ValueError("Generator and detector split seeds must match")
    if checkpoint.get("categories") != args.categories:
        raise ValueError("Generator checkpoint categories must match requested categories")
    if checkpoint.get("image_size") != 128:
        raise ValueError("Detector experiment currently requires 128x128 generator inputs")
    if not 1 <= args.sampling_steps <= checkpoint["timesteps"]:
        raise ValueError("sampling-steps must be within the generator timestep range")

    generator_state, generator_weights = _select_generator_weights(
        checkpoint,
        args.generator_weights,
    )
    generator = ConditionalUNet(base_channels=checkpoint["base_channels"]).to(device)
    generator.load_state_dict(generator_state)
    generator.eval()
    diffusion = GaussianDiffusion(timesteps=checkpoint["timesteps"]).to(device)
    diffusion.load_state_dict(checkpoint["diffusion_state_dict"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, object]] = {}
    for category_index, category in enumerate(args.categories):
        if category not in split_metadata:
            raise ValueError(f"Category {category!r} is missing from the saved split")
        healthy_train = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=checkpoint["image_size"],
        )
        train_indices, validation_indices = split_indices(
            len(healthy_train),
            validation_fraction=checkpoint["validation_fraction"],
            seed=args.seed + category_index,
        )
        saved_split = split_metadata[category]
        if (
            train_indices != saved_split["train_indices"]
            or validation_indices != saved_split["validation_indices"]
        ):
            raise ValueError(f"Saved split for {category} does not match the generator run")
        synthetic_sample_count = (
            len(train_indices)
            if args.synthetic_samples == "all"
            else int(args.synthetic_samples)
        )
        conditions, masks, procedural_targets, generated_targets = _prepare_synthetic_pairs(
            healthy_train,
            train_indices,
            synthetic_sample_count,
            category_index,
            0,
            args,
            generator,
            diffusion,
            device,
        )
        full_training = len(validation_indices) == 0
        val_conditions = val_masks = val_procedural_targets = val_generated_targets = None
        if not full_training:
            val_conditions, val_masks, val_procedural_targets, val_generated_targets = (
                _prepare_synthetic_pairs(
                    healthy_train,
                    validation_indices,
                    args.validation_samples,
                    category_index,
                    1_000_000,
                    args,
                    generator,
                    diffusion,
                    device,
                )
            )
        category_results: dict[str, object] = {
            "train_images": len(train_indices),
            "synthetic_samples": synthetic_sample_count,
            "validation_samples": args.validation_samples,
        }
        test_data = None
        if args.evaluate_test:
            test_data = MvtecADDataset(
                root=args.data_root,
                split="test",
                categories=[category],
                image_size=checkpoint["image_size"],
            )
            category_results["padim_reference"] = padim_reference["categories"][category]

        for variant, synthetic_targets, validation_targets in (
            ("structured_procedural", procedural_targets, val_procedural_targets),
            ("structured_ddpm", generated_targets, val_generated_targets),
        ):
            model, final_loss = _train_detector(
                images=synthetic_targets,
                masks=masks,
                normal_images=conditions,
                args=args,
                device=device,
                seed=args.detector_seed + category_index,
            )
            metrics: dict[str, object] = {"final_training_loss": final_loss}
            if not full_training:
                assert val_conditions is not None
                assert val_masks is not None
                assert validation_targets is not None
                validation_images = torch.cat((validation_targets, val_conditions), dim=0)
                validation_masks = torch.cat(
                    (val_masks, torch.zeros_like(val_masks)),
                    dim=0,
                )
                metrics["validation"] = _evaluate_synthetic_pairs(
                    model,
                    validation_images,
                    validation_masks,
                    args.batch_size,
                    device,
                )
            if test_data is not None:
                metrics["official_test"] = _evaluate_detector(
                    model,
                    test_data,
                    args.batch_size,
                    device,
                )
            category_results[variant] = metrics
            checkpoint_path = args.output_dir / f"{category}_{variant}.pt"
            torch.save(
                {
                    "category": category,
                    "variant": variant,
                    "state_dict": model.state_dict(),
                    "base_channels": args.base_channels,
                    "image_size": checkpoint["image_size"],
                    "synthetic_samples": synthetic_sample_count,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "detector_seed": args.detector_seed,
                    "generator_checkpoint": str(args.generator_checkpoint),
                    "generator_weights": generator_weights,
                },
                checkpoint_path,
            )
            if "validation" in metrics:
                validation_metrics = cast(dict[str, float], metrics["validation"])
                print(
                    f"{category} {variant}: validation image AUROC="
                    f"{validation_metrics['image_auroc']:.4f}, "
                    f"pixel AUROC={validation_metrics['pixel_auroc']:.4f}"
                )
            if test_data is not None:
                test_metrics = cast(dict[str, float], metrics["official_test"])
                print(
                    f"{category} {variant}: official test image AUROC="
                    f"{test_metrics['image_auroc']:.4f}, "
                    f"pixel AUROC={test_metrics['pixel_auroc']:.4f}"
                )
        results[category] = category_results

    summary = {
        "evaluation": (
            "official MVTec AD test split; run only when --evaluate-test is supplied"
            if args.evaluate_test
            else "held-out synthetic validation pairs; official test split not loaded"
        ),
        "generator_checkpoint": str(args.generator_checkpoint),
        "generator_weights": generator_weights,
        "synthetic_style": "structured",
        "synthetic_samples_per_category": (
            "all" if args.synthetic_samples == "all" else int(args.synthetic_samples)
        ),
        "validation_samples_per_category": args.validation_samples,
        "epochs": args.epochs,
        "seed": args.seed,
        "detector_seed": args.detector_seed,
        "categories": results,
    }
    summary_path = args.output_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {summary_path}")


if __name__ == "__main__":
    main()
