import pytest
import torch
from torch import Tensor, nn

from industryguard.diffusion import GaussianDiffusion
from industryguard.models import ConditionalUNet


def test_conditional_unet_predicts_rgb_noise_at_input_resolution() -> None:
    model = ConditionalUNet(base_channels=8)
    noisy = torch.randn(2, 3, 32, 32)
    condition = torch.rand_like(noisy)
    mask = torch.zeros(2, 1, 32, 32)
    timesteps = torch.tensor([0, 7])

    prediction = model(noisy, condition, mask, timesteps)

    assert prediction.shape == noisy.shape
    assert torch.isfinite(prediction).all()


def test_conditional_unet_rejects_non_divisible_image_sizes() -> None:
    model = ConditionalUNet(base_channels=8)

    with pytest.raises(ValueError, match="divisible by four"):
        model(
            torch.randn(1, 3, 30, 32),
            torch.rand(1, 3, 30, 32),
            torch.zeros(1, 1, 30, 32),
            torch.tensor([0]),
        )


def test_diffusion_training_loss_backpropagates() -> None:
    torch.manual_seed(4)
    model = ConditionalUNet(base_channels=8)
    diffusion = GaussianDiffusion(timesteps=8)
    target = torch.rand(2, 3, 32, 32)
    condition = torch.rand_like(target)
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1

    loss = diffusion.training_loss(
        model,
        target,
        condition,
        mask,
        timesteps=torch.tensor([1, 6]),
        noise=torch.randn_like(target),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())


class _ZeroNoiseModel(nn.Module):
    def forward(
        self,
        noisy_image: Tensor,
        condition_image: Tensor,
        mask: Tensor,
        timesteps: Tensor,
    ) -> Tensor:
        return torch.zeros_like(noisy_image)


class _OracleNoiseModel(nn.Module):
    def __init__(self, diffusion: GaussianDiffusion, clean_image: Tensor) -> None:
        super().__init__()
        self.diffusion = diffusion
        self.clean_image = clean_image

    def forward(
        self,
        noisy_image: Tensor,
        condition_image: Tensor,
        mask: Tensor,
        timesteps: Tensor,
    ) -> Tensor:
        alpha = self.diffusion.alpha_cumulative[timesteps].view(-1, 1, 1, 1)
        clean_image = self.clean_image.to(noisy_image.device)
        return (noisy_image - alpha.sqrt() * clean_image) / (1 - alpha).sqrt()


def test_ddim_sampling_preserves_pixels_outside_mask() -> None:
    torch.manual_seed(9)
    diffusion = GaussianDiffusion(timesteps=8)
    condition = torch.rand(1, 3, 16, 16)
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, 4:12, 4:12] = 1

    generated = diffusion.sample(
        _ZeroNoiseModel(),
        condition,
        mask,
        sampling_steps=4,
    )

    outside_mask = ~mask.bool().expand_as(condition)
    torch.testing.assert_close(generated[outside_mask], condition[outside_mask])
    assert generated.shape == condition.shape
    assert torch.all((generated >= 0) & (generated <= 1))


def test_oracle_noise_predictor_has_zero_training_loss() -> None:
    diffusion = GaussianDiffusion(timesteps=8)
    target = torch.rand(2, 3, 16, 16)
    condition = torch.rand_like(target)
    mask = torch.zeros(2, 1, 16, 16)
    mask[:, :, 4:12, 4:12] = 1
    clean_target = target.mul(2).sub(1)
    oracle = _OracleNoiseModel(diffusion, clean_target)
    timesteps = torch.tensor([1, 6])
    noise = torch.randn_like(target)

    loss = diffusion.training_loss(
        oracle,
        target,
        condition,
        mask,
        timesteps=timesteps,
        noise=noise,
    )

    assert loss.item() < 1e-10


def test_oracle_noise_predictor_reconstructs_target_inside_mask() -> None:
    diffusion = GaussianDiffusion(timesteps=16)
    condition = torch.full((1, 3, 16, 16), 0.25)
    target = torch.full_like(condition, 0.25)
    target[:, :, 4:12, 4:12] = 0.8
    mask = torch.zeros(1, 1, 16, 16)
    mask[:, :, 4:12, 4:12] = 1
    oracle = _OracleNoiseModel(diffusion, target.mul(2).sub(1))

    generated = diffusion.sample(
        oracle,
        condition,
        mask,
        sampling_steps=16,
    )

    expected = mask * target + (1 - mask) * condition
    torch.testing.assert_close(generated, expected, atol=1e-5, rtol=1e-5)
