import pytest
import torch
from torch.utils.data import DataLoader

from industryguard.detection.padim import PadimBaseline
from industryguard.evaluation.metrics import binary_auroc


def test_binary_auroc_handles_ties() -> None:
    targets = torch.tensor([0, 0, 1, 1])
    scores = torch.tensor([0.1, 0.4, 0.35, 0.8])

    assert binary_auroc(targets, scores) == pytest.approx(0.75)
    assert binary_auroc(torch.tensor([0, 1, 0, 1]), torch.ones(4)) == pytest.approx(0.5)


def test_binary_auroc_rejects_single_class_targets() -> None:
    with pytest.raises(ValueError, match="at least one positive and one negative"):
        binary_auroc(torch.zeros(3), torch.arange(3))


def test_padim_fits_healthy_features_and_returns_anomaly_maps() -> None:
    torch.manual_seed(7)
    images = torch.rand(3, 3, 32, 32)
    loader = DataLoader(
        [{"image": image} for image in images],
        batch_size=2,
    )
    model = PadimBaseline(embedding_dim=8, pretrained=False, seed=3)

    model.fit(loader)
    maps = model.anomaly_map(images[:2])

    assert model.is_fitted
    assert maps.shape == (2, 1, 32, 32)
    assert torch.isfinite(maps).all()


def test_padim_requires_fit_before_scoring() -> None:
    model = PadimBaseline(embedding_dim=8, pretrained=False)

    with pytest.raises(RuntimeError, match="Call fit"):
        model.anomaly_map(torch.rand(1, 3, 32, 32))


def test_fitted_state_dict_loads_into_new_model() -> None:
    torch.manual_seed(7)
    images = torch.rand(3, 3, 32, 32)
    loader = DataLoader([{"image": image} for image in images], batch_size=2)
    fitted = PadimBaseline(embedding_dim=8, pretrained=False, seed=3)
    fitted.fit(loader)

    restored = PadimBaseline(embedding_dim=8, pretrained=False, seed=3)
    restored.load_state_dict(fitted.state_dict())

    assert restored.is_fitted
    torch.testing.assert_close(restored.anomaly_map(images[:1]), fitted.anomaly_map(images[:1]))
