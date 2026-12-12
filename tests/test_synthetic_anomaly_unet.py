import pytest
import torch

from industryguard.detection import SyntheticAnomalyUNet


def test_synthetic_anomaly_unet_predicts_full_resolution_logits() -> None:
    model = SyntheticAnomalyUNet(base_channels=8)
    images = torch.rand(2, 3, 32, 32)

    logits = model(images)

    assert logits.shape == (2, 1, 32, 32)
    assert torch.isfinite(logits).all()


def test_synthetic_anomaly_unet_rejects_invalid_image_size() -> None:
    model = SyntheticAnomalyUNet(base_channels=8)

    with pytest.raises(ValueError, match="divisible by four"):
        model(torch.rand(1, 3, 30, 32))
