import sys

import pytest
import torch
from scripts.evaluate_synthetic_detectors import _parse_args, _select_generator_weights


def test_detector_seed_defaults_to_data_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_synthetic_detectors.py",
            "--split-file",
            "split.json",
            "--generator-checkpoint",
            "model.pt",
            "--seed",
            "4",
        ],
    )

    args = _parse_args()

    assert args.seed == 4
    assert args.detector_seed == 4


def test_detector_seed_can_vary_without_changing_data_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_synthetic_detectors.py",
            "--split-file",
            "split.json",
            "--generator-checkpoint",
            "model.pt",
            "--seed",
            "0",
            "--detector-seed",
            "3",
        ],
    )

    args = _parse_args()

    assert args.seed == 0
    assert args.detector_seed == 3


def test_auto_generator_weights_prefers_ema() -> None:
    raw = {"weight": torch.tensor([1.0])}
    ema = {"weight": torch.tensor([2.0])}

    state, selected = _select_generator_weights(
        {"model_state_dict": raw, "ema_model_state_dict": ema},
        "auto",
    )

    assert state is ema
    assert selected == "ema"


def test_auto_generator_weights_falls_back_to_raw() -> None:
    raw = {"weight": torch.tensor([1.0])}

    state, selected = _select_generator_weights({"model_state_dict": raw}, "auto")

    assert state is raw
    assert selected == "raw"


def test_explicit_ema_selection_requires_ema_weights() -> None:
    with pytest.raises(ValueError, match="EMA generator weights"):
        _select_generator_weights({"model_state_dict": {}}, "ema")
