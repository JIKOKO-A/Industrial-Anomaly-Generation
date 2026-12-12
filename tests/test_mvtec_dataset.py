from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from industryguard.data.mvtec import MvtecADDataset


def _write_image(path: Path, value: int, size: tuple[int, int] = (8, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(path)


def _write_mask(path: Path, size: tuple[int, int] = (8, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    mask[2:6, 2:6] = 255
    Image.fromarray(mask).save(path)


@pytest.fixture
def mvtec_root(tmp_path: Path) -> Path:
    root = tmp_path / "mvtec_ad"
    _write_image(root / "bottle" / "train" / "good" / "train.png", 100)
    _write_image(root / "bottle" / "test" / "good" / "healthy.png", 120)
    _write_image(root / "bottle" / "test" / "crack" / "defect.png", 200)
    _write_mask(
        root / "bottle" / "ground_truth" / "crack" / "defect_mask.png"
    )
    return root


def test_training_split_indexes_only_healthy_images(mvtec_root: Path) -> None:
    dataset = MvtecADDataset(mvtec_root, split="train", categories=["bottle"])

    assert len(dataset) == 1
    sample = dataset[0]
    assert sample["defect_type"] == "good"
    assert sample["label"] == 0
    assert torch.count_nonzero(sample["mask"]) == 0


def test_test_split_returns_binary_anomaly_mask_and_metadata(
    mvtec_root: Path,
) -> None:
    dataset = MvtecADDataset(
        mvtec_root, split="test", categories=["bottle"], image_size=(4, 6)
    )
    anomalous_index = next(
        index for index, sample in enumerate(dataset.samples) if sample.label == 1
    )
    sample = dataset[anomalous_index]

    assert sample["image"].shape == (3, 4, 6)
    assert sample["mask"].shape == (1, 4, 6)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].dtype == torch.float32
    assert set(torch.unique(sample["mask"]).tolist()) <= {0.0, 1.0}
    assert torch.count_nonzero(sample["mask"]) > 0
    assert sample["category"] == "bottle"
    assert sample["defect_type"] == "crack"
    assert sample["label"] == 1


def test_missing_anomaly_mask_fails_clearly(mvtec_root: Path) -> None:
    (mvtec_root / "bottle" / "ground_truth" / "crack" / "defect_mask.png").unlink()

    with pytest.raises(FileNotFoundError, match="No ground-truth mask found"):
        MvtecADDataset(mvtec_root, split="test", categories=["bottle"])


def test_invalid_split_fails_clearly(mvtec_root: Path) -> None:
    with pytest.raises(ValueError, match="split must be"):
        MvtecADDataset(mvtec_root, split="validation", categories=["bottle"])
