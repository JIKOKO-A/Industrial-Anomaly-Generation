from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from industryguard.data import MvtecADDataset
from industryguard.synthesis import SyntheticDefectDataset, SyntheticDefectTransform


def test_synthetic_transform_is_localized_and_returns_binary_mask() -> None:
    torch.manual_seed(12)
    image = torch.rand(3, 64, 64)
    target, mask = SyntheticDefectTransform()(image)
    inside = mask.bool().expand_as(image)

    assert target.shape == image.shape
    assert mask.shape == (1, 64, 64)
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}
    assert 0.02 <= mask.mean().item() <= 0.15
    assert torch.equal(target[~inside], image[~inside])
    assert not torch.equal(target[inside], image[inside])


def test_synthetic_transform_rejects_non_rgb_input() -> None:
    with pytest.raises(ValueError, match="shape"):
        SyntheticDefectTransform()(torch.rand(1, 32, 32))


def test_synthetic_transform_uses_healthy_donor_texture() -> None:
    source = torch.zeros(3, 64, 64)
    donor = torch.ones_like(source)
    torch.manual_seed(21)
    target, mask = SyntheticDefectTransform()(source, donor)
    inside = mask.bool().expand_as(source)

    assert torch.equal(target[~inside], source[~inside])
    assert target[inside].mean().item() > 0.5


def test_structured_style_preserves_donor_color_and_localization() -> None:
    source = torch.zeros(3, 64, 64)
    donor = torch.full_like(source, 0.5)
    torch.manual_seed(21)

    target, mask = SyntheticDefectTransform(texture_style="structured")(source, donor)

    inside = mask.bool().expand_as(source)
    assert torch.equal(target[~inside], source[~inside])
    assert torch.equal(target[0][mask[0].bool()], target[1][mask[0].bool()])
    assert torch.equal(target[1][mask[0].bool()], target[2][mask[0].bool()])


def test_synthetic_transform_rejects_unknown_texture_style() -> None:
    with pytest.raises(ValueError, match="texture_style"):
        SyntheticDefectTransform(texture_style="unknown")  # type: ignore[arg-type]


def test_synthetic_dataset_wraps_healthy_mvtec_images(tmp_path: Path) -> None:
    image_path = tmp_path / "bottle" / "train" / "good" / "000.png"
    image_path.parent.mkdir(parents=True)
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(image_path)
    Image.fromarray(np.full((32, 32, 3), 220, dtype=np.uint8)).save(
        image_path.with_name("001.png")
    )
    healthy = MvtecADDataset(
        root=tmp_path,
        split="train",
        categories=["bottle"],
        image_size=32,
    )

    sample = SyntheticDefectDataset(healthy)[0]

    assert sample["condition"].shape == (3, 32, 32)
    assert sample["target"].shape == (3, 32, 32)
    assert sample["mask"].shape == (1, 32, 32)
    assert sample["category"] == "bottle"
    assert sample["defect_type"] == "synthetic"
    assert sample["image_path"].endswith("000.png")
    assert sample["texture_source_path"] != sample["image_path"]
