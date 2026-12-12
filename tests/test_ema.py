import pytest
import torch
from torch import nn

from industryguard.utils import ModelEMA


def test_ema_warmup_tracks_but_smooths_source_parameters() -> None:
    source = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        source.weight.fill_(0)
    ema = ModelEMA(source, decay=0.9)
    with torch.no_grad():
        source.weight.fill_(1)

    ema.update(source)

    assert ema.updates == 1
    assert torch.all(ema.model.weight > 0)
    assert torch.all(ema.model.weight < source.weight)


def test_ema_rejects_invalid_decay() -> None:
    with pytest.raises(ValueError, match=r"decay must be in \[0, 1\)"):
        ModelEMA(nn.Linear(2, 1), decay=1)
