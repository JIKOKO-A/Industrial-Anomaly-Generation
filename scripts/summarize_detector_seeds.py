"""Aggregate repeated synthetic-validation detector experiments across seeds."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

_CONFIGURATION_KEYS = (
    "evaluation",
    "generator_checkpoint",
    "generator_weights",
    "synthetic_style",
    "synthetic_samples_per_category",
    "validation_samples_per_category",
    "epochs",
    "seed",
)
_EXPECTED_EVALUATION = "held-out synthetic validation pairs; official test split not loaded"
_VARIANTS = ("structured_procedural", "structured_ddpm")
_METRICS = ("image_auroc", "pixel_auroc")


def summarize_results(paths: list[Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two detector-seed result files are required")

    runs: dict[int, dict[str, Any]] = {}
    configuration: dict[str, Any] | None = None
    category_order: list[str] | None = None
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("evaluation") != _EXPECTED_EVALUATION:
            raise ValueError(f"{path} is not a synthetic-validation-only result")
        current_configuration = {key: result.get(key) for key in _CONFIGURATION_KEYS}
        if configuration is None:
            configuration = current_configuration
        elif current_configuration != configuration:
            raise ValueError(f"Experiment configuration in {path} does not match other runs")

        detector_seed = result.get("detector_seed", result["seed"])
        if not isinstance(detector_seed, int) or detector_seed < 0:
            raise ValueError(f"Invalid detector seed in {path}")
        if detector_seed in runs:
            raise ValueError(f"Duplicate detector seed {detector_seed}")

        categories = result.get("categories")
        if not isinstance(categories, dict) or not categories:
            raise ValueError(f"No category results found in {path}")
        if category_order is None:
            category_order = list(categories)
        elif set(categories) != set(category_order):
            raise ValueError(f"Category results in {path} do not match other runs")

        variant_results: dict[str, dict[str, float]] = {}
        wins: dict[str, int] = {}
        for variant in _VARIANTS:
            variant_results[variant] = {}
            for metric in _METRICS:
                scores = [
                    categories[category][variant]["validation"][metric]
                    for category in category_order
                ]
                variant_results[variant][metric] = statistics.mean(scores)
                if variant == "structured_ddpm":
                    wins[metric] = sum(
                        categories[category]["structured_ddpm"]["validation"][metric]
                        > categories[category]["structured_procedural"]["validation"][metric]
                        for category in category_order
                    )
        runs[detector_seed] = {
            "macro_auroc": variant_results,
            "ddpm_category_wins": wins,
            "source": str(path),
        }

    ordered_runs = {str(seed): runs[seed] for seed in sorted(runs)}
    aggregate: dict[str, Any] = {}
    for variant in _VARIANTS:
        aggregate[variant] = {}
        for metric in _METRICS:
            values = [run["macro_auroc"][variant][metric] for run in runs.values()]
            aggregate[variant][metric] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values),
            }
    for metric in _METRICS:
        values = [run["ddpm_category_wins"][metric] for run in runs.values()]
        aggregate[f"ddpm_category_wins_{metric}"] = {
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values),
        }

    if configuration is None or category_order is None:
        raise RuntimeError("No experiment configuration was loaded")
    return {
        **configuration,
        "categories": category_order,
        "detector_seeds": sorted(runs),
        "interpretation": (
            "Variation covers detector initialization/minibatch seed only; "
            "generator, split, and synthetic pairs are fixed."
        ),
        "runs": ordered_runs,
        "aggregate": aggregate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("metrics", nargs="+", type=Path)
    args = parser.parse_args()
    summary = summarize_results(args.metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved detector-seed summary to {args.output}")


if __name__ == "__main__":
    main()
