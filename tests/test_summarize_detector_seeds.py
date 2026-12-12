import json
from pathlib import Path
from typing import Any

import pytest
from scripts.summarize_detector_seeds import summarize_results


def _write_metrics(path: Path, seed: int, offset: float = 0.0) -> Path:
    categories: dict[str, Any] = {}
    for category_index, category in enumerate(("a", "b")):
        procedural = 0.4 + category_index * 0.2 + offset
        ddpm = 0.6 + category_index * 0.2 - offset
        categories[category] = {
            "structured_procedural": {
                "validation": {
                    "image_auroc": procedural,
                    "pixel_auroc": procedural,
                }
            },
            "structured_ddpm": {
                "validation": {
                    "image_auroc": ddpm,
                    "pixel_auroc": ddpm,
                }
            },
        }
    metrics = {
        "evaluation": "held-out synthetic validation pairs; official test split not loaded",
        "generator_checkpoint": "generator.pt",
        "generator_weights": "ema",
        "synthetic_style": "structured",
        "synthetic_samples_per_category": 32,
        "validation_samples_per_category": 8,
        "epochs": 8,
        "seed": 0,
        "detector_seed": seed,
        "categories": categories,
    }
    path.write_text(json.dumps(metrics), encoding="utf-8")
    return path


def test_summarize_results_aggregates_detector_seeds(tmp_path: Path) -> None:
    first = _write_metrics(tmp_path / "seed0.json", seed=0)
    second = _write_metrics(tmp_path / "seed1.json", seed=1, offset=0.1)

    summary = summarize_results([first, second])

    assert summary["detector_seeds"] == [0, 1]
    assert summary["aggregate"]["structured_procedural"]["image_auroc"]["mean"] == pytest.approx(
        0.55
    )
    assert summary["aggregate"]["structured_ddpm"]["image_auroc"]["mean"] == pytest.approx(
        0.65
    )
    assert summary["aggregate"]["ddpm_category_wins_image_auroc"]["mean"] == pytest.approx(
        1
    )


def test_summarize_results_rejects_official_test_metrics(tmp_path: Path) -> None:
    metrics = _write_metrics(tmp_path / "official.json", seed=0)
    data = json.loads(metrics.read_text(encoding="utf-8"))
    data["evaluation"] = "official MVTec AD test split"
    metrics.write_text(json.dumps(data), encoding="utf-8")
    second = _write_metrics(tmp_path / "seed1.json", seed=1)

    with pytest.raises(ValueError, match="synthetic-validation-only"):
        summarize_results([metrics, second])


def test_summarize_results_rejects_mismatched_experiment_configuration(
    tmp_path: Path,
) -> None:
    first = _write_metrics(tmp_path / "seed0.json", seed=0)
    second = _write_metrics(tmp_path / "seed1.json", seed=1)
    data = json.loads(second.read_text(encoding="utf-8"))
    data["validation_samples_per_category"] = 16
    second.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        summarize_results([first, second])
