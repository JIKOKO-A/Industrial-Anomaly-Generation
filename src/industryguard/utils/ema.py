"""Exponential moving average of model parameters for diffusion sampling."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


class ModelEMA:
    """Maintain a frozen, warm-started exponential moving average of a model."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not 0 <= decay < 1:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.model = deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_parameters = dict(self.model.named_parameters())
        current_parameters = dict(model.named_parameters())
        if ema_parameters.keys() != current_parameters.keys():
            raise ValueError("EMA and source models must have matching parameter names")

        self.updates += 1
        warmup_decay = (1 + self.updates) / (10 + self.updates)
        decay = min(self.decay, warmup_decay)
        for name, ema_parameter in ema_parameters.items():
            ema_parameter.lerp_(current_parameters[name], 1 - decay)

        ema_buffers = dict(self.model.named_buffers())
        current_buffers = dict(model.named_buffers())
        if ema_buffers.keys() != current_buffers.keys():
            raise ValueError("EMA and source models must have matching buffer names")
        for name, ema_buffer in ema_buffers.items():
            ema_buffer.copy_(current_buffers[name])
