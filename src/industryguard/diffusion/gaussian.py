"""Gaussian DDPM forward process, masked objective, and DDIM sampling."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class GaussianDiffusion(nn.Module):
    """Linear-beta DDPM schedule for RGB images stored in ``[0, 1]``."""

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        outside_mask_weight: float = 0.05,
    ) -> None:
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        if not 0 < beta_start < beta_end < 1:
            raise ValueError("betas must satisfy 0 < beta_start < beta_end < 1")
        if not 0 <= outside_mask_weight <= 1:
            raise ValueError("outside_mask_weight must be between 0 and 1")

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1 - betas
        alpha_cumulative = alphas.cumprod(dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumulative", alpha_cumulative)
        self.register_buffer("sqrt_alpha_cumulative", alpha_cumulative.sqrt())
        self.register_buffer("sqrt_one_minus_alpha_cumulative", (1 - alpha_cumulative).sqrt())
        self.outside_mask_weight = outside_mask_weight

    @property
    def timesteps(self) -> int:
        return self.betas.numel()

    @staticmethod
    def _normalize_image(image: Tensor) -> Tensor:
        return image.mul(2).sub(1)

    @staticmethod
    def _validate_pair(target: Tensor, condition: Tensor, mask: Tensor) -> None:
        if target.ndim != 4 or target.shape[1] != 3:
            raise ValueError("target must have shape (batch, 3, height, width)")
        if condition.shape != target.shape:
            raise ValueError("condition and target must have identical shapes")
        expected_mask_shape = (target.shape[0], 1, target.shape[2], target.shape[3])
        if mask.shape != expected_mask_shape:
            raise ValueError(f"mask must have shape {expected_mask_shape}, got {tuple(mask.shape)}")

    def _extract(self, values: Tensor, timesteps: Tensor, reference: Tensor) -> Tensor:
        return values.gather(0, timesteps).view(-1, 1, 1, 1).to(reference.dtype)

    def q_sample(self, clean_image: Tensor, timesteps: Tensor, noise: Tensor) -> Tensor:
        """Add scheduled Gaussian noise to an image already scaled to ``[-1, 1]``."""
        if noise.shape != clean_image.shape:
            raise ValueError("noise and clean_image must have identical shapes")
        alpha = self._extract(self.sqrt_alpha_cumulative, timesteps, clean_image)
        sigma = self._extract(self.sqrt_one_minus_alpha_cumulative, timesteps, clean_image)
        return alpha * clean_image + sigma * noise

    def training_loss(
        self,
        model: nn.Module,
        target: Tensor,
        condition: Tensor,
        mask: Tensor,
        timesteps: Tensor | None = None,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Predict injected noise, emphasizing the defect mask over intact pixels."""
        self._validate_pair(target, condition, mask)
        target = self._normalize_image(target)
        condition = self._normalize_image(condition)
        mask = mask.to(device=target.device, dtype=target.dtype).clamp(0, 1)
        batch_size = target.shape[0]

        if timesteps is None:
            timesteps = torch.randint(self.timesteps, (batch_size,), device=target.device)
        if timesteps.shape != (batch_size,):
            raise ValueError("timesteps must contain one value per batch item")
        timesteps = timesteps.to(device=target.device, dtype=torch.long)
        if torch.any((timesteps < 0) | (timesteps >= self.timesteps)):
            raise ValueError(f"timesteps must be in [0, {self.timesteps - 1}]")
        if noise is None:
            noise = torch.randn_like(target)
        elif noise.shape != target.shape:
            raise ValueError("noise and target must have identical shapes")

        noisy_target = self.q_sample(target, timesteps, noise)
        predicted_noise = model(noisy_target, condition, mask, timesteps)
        if predicted_noise.shape != noise.shape:
            raise ValueError(
                f"model output must have shape {tuple(noise.shape)}, "
                f"got {tuple(predicted_noise.shape)}"
            )

        pixel_weights = mask + self.outside_mask_weight * (1 - mask)
        squared_error = (predicted_noise.float() - noise.float()).square()
        denominator = pixel_weights.sum() * target.shape[1]
        return (squared_error * pixel_weights).sum() / denominator.clamp_min(1)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        condition: Tensor,
        mask: Tensor,
        sampling_steps: int = 50,
        eta: float = 0.0,
    ) -> Tensor:
        """Generate masked defects with DDIM and copy intact pixels from the condition."""
        if condition.ndim != 4 or condition.shape[1] != 3:
            raise ValueError("condition must have shape (batch, 3, height, width)")
        expected_mask_shape = (condition.shape[0], 1, condition.shape[2], condition.shape[3])
        if mask.shape != expected_mask_shape:
            raise ValueError(f"mask must have shape {expected_mask_shape}, got {tuple(mask.shape)}")
        if not 1 <= sampling_steps <= self.timesteps:
            raise ValueError(f"sampling_steps must be between 1 and {self.timesteps}")
        if eta < 0:
            raise ValueError("eta must be non-negative")

        condition = self._normalize_image(condition)
        mask = mask.to(device=condition.device, dtype=condition.dtype).clamp(0, 1)
        timestep_values = torch.linspace(
            self.timesteps - 1,
            0,
            sampling_steps,
            device=condition.device,
        ).round().long().unique_consecutive()
        sample = torch.randn_like(condition)
        known_noise = torch.randn_like(condition)

        for index, timestep in enumerate(timestep_values):
            timestep_batch = timestep.expand(condition.shape[0])
            alpha_t = self.alpha_cumulative[timestep]
            sample = mask * sample + (1 - mask) * (
                alpha_t.sqrt() * condition + (1 - alpha_t).sqrt() * known_noise
            )
            predicted_noise = model(sample, condition, mask, timestep_batch)
            predicted_clean = (
                sample - (1 - alpha_t).sqrt() * predicted_noise
            ) / alpha_t.sqrt()

            if index + 1 == timestep_values.numel():
                sample = predicted_clean
                continue

            previous_timestep = timestep_values[index + 1]
            alpha_previous = self.alpha_cumulative[previous_timestep]
            sigma = eta * torch.sqrt(
                ((1 - alpha_previous) / (1 - alpha_t))
                * (1 - alpha_t / alpha_previous)
            )
            direction = (1 - alpha_previous - sigma.square()).clamp_min(0).sqrt()
            sample = (
                alpha_previous.sqrt() * predicted_clean
                + direction * predicted_noise
                + sigma * torch.randn_like(sample)
            )

        sample = mask * sample + (1 - mask) * condition
        return sample.add(1).div(2).clamp(0, 1)
