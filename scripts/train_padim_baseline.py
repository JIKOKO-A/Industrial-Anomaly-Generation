"""Fit and evaluate the healthy-only PaDiM baseline on MVTec AD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from industryguard.data import MvtecADDataset
from industryguard.detection.padim import PadimBaseline
from industryguard.evaluation.metrics import binary_auroc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "wood"])
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline/padim"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if args.image_size <= 0 or args.batch_size <= 0 or args.embedding_dim <= 0:
        parser.error("image-size, batch-size, and embedding-dim must be positive")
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


def _evaluate(
    model: PadimBaseline,
    loader: DataLoader[dict[str, object]],
    device: torch.device,
) -> dict[str, float]:
    image_scores: list[Tensor] = []
    image_labels: list[Tensor] = []
    pixel_scores: list[Tensor] = []
    pixel_labels: list[Tensor] = []

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            images = cast(Tensor, batch["image"]).to(device)
            masks = cast(Tensor, batch["mask"])
            labels = cast(Tensor, batch["label"])
            maps = model.anomaly_map(images).cpu()
            image_scores.append(maps.flatten(start_dim=1).amax(dim=1))
            image_labels.append(labels.cpu())
            pixel_scores.append(maps.flatten())
            pixel_labels.append(masks.flatten())

    return {
        "image_auroc": binary_auroc(torch.cat(image_labels), torch.cat(image_scores)),
        "pixel_auroc": binary_auroc(torch.cat(pixel_labels), torch.cat(pixel_scores)),
    }


def main() -> None:
    args = _parse_args()
    device = _get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    model = PadimBaseline(
        embedding_dim=args.embedding_dim,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    ).to(device)
    results: dict[str, dict[str, float]] = {}

    for category in args.categories:
        train_data = MvtecADDataset(
            root=args.data_root,
            split="train",
            categories=[category],
            image_size=args.image_size,
        )
        test_data = MvtecADDataset(
            root=args.data_root,
            split="test",
            categories=[category],
            image_size=args.image_size,
        )
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        test_loader = DataLoader(
            test_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

        model.fit(train_loader)
        metrics = _evaluate(model, test_loader, device)
        results[category] = metrics
        checkpoint = {
            "category": category,
            "image_size": args.image_size,
            "embedding_dim": args.embedding_dim,
            "seed": args.seed,
            "state_dict": model.state_dict(),
            "metrics": metrics,
        }
        torch.save(checkpoint, args.output_dir / f"{category}.pt")
        print(
            f"{category}: image AUROC={metrics['image_auroc']:.4f}, "
            f"pixel AUROC={metrics['pixel_auroc']:.4f}"
        )

    summary = {
        "method": "PaDiM-style ResNet18",
        "pretrained": not args.no_pretrained,
        "device": str(device),
        "image_size": args.image_size,
        "embedding_dim": args.embedding_dim,
        "seed": args.seed,
        "categories": results,
    }
    summary_path = args.output_dir / "metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved metrics to {summary_path}")


if __name__ == "__main__":
    main()
