"""PaDiM-style anomaly detection with a pretrained ResNet18 feature extractor."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18


class PadimBaseline(nn.Module):
    """Model healthy feature distributions independently at each image location."""

    def __init__(
        self,
        embedding_dim: int = 32,
        pretrained: bool = True,
        regularization: float = 0.01,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not 1 <= embedding_dim <= 192:
            raise ValueError(f"embedding_dim must be between 1 and 192, got {embedding_dim}")
        if regularization <= 0:
            raise ValueError(f"regularization must be positive, got {regularization}")

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()
        self.backbone.eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

        generator = torch.Generator().manual_seed(seed)
        channels = torch.randperm(192, generator=generator)[:embedding_dim]
        self.register_buffer("selected_channels", channels)
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("precision", torch.empty(0))
        self.regularization = regularization

    @property
    def is_fitted(self) -> bool:
        return self.mean.numel() > 0

    def load_state_dict(
        self,
        state_dict: dict[str, Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        for name in ("mean", "precision"):
            saved_value = state_dict.get(name)
            if isinstance(saved_value, Tensor) and self._buffers[name].shape != saved_value.shape:
                self._buffers[name] = torch.empty_like(saved_value, device=self.image_mean.device)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def extract_features(self, images: Tensor) -> Tensor:
        """Return deterministic, ImageNet-normalized multiscale features."""
        normalized = (images - self.image_mean) / self.image_std
        x = self.backbone.relu(self.backbone.bn1(self.backbone.conv1(normalized)))
        x = self.backbone.maxpool(x)
        layer1 = self.backbone.layer1(x)
        layer2 = self.backbone.layer2(layer1)
        layer2 = F.interpolate(
            layer2, size=layer1.shape[-2:], mode="bilinear", align_corners=False
        )
        features = torch.cat((layer1, layer2), dim=1)
        return features.index_select(1, self.selected_channels)

    @torch.no_grad()
    def fit(self, batches: Iterable[dict[str, object]]) -> None:
        """Estimate a regularized Gaussian feature distribution from healthy images."""
        self.eval()
        feature_batches: list[Tensor] = []
        for batch in batches:
            images = batch.get("image")
            if not isinstance(images, Tensor):
                raise TypeError("Each training batch must contain an image tensor")
            feature_batches.append(self.extract_features(images.to(self.image_mean.device)).cpu())

        if not feature_batches:
            raise ValueError("Cannot fit PaDiM without healthy training images")

        features = torch.cat(feature_batches, dim=0).to(self.image_mean.device)
        sample_count, channels, height, width = features.shape
        if sample_count < 2:
            raise ValueError("At least two healthy training images are required")

        location_features = features.permute(0, 2, 3, 1).reshape(
            sample_count, height * width, channels
        )
        mean = location_features.mean(dim=0)
        centered = location_features - mean
        covariance = torch.einsum("nld,nle->lde", centered, centered) / (sample_count - 1)

        location_variance = covariance.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        identity = torch.eye(channels, device=covariance.device, dtype=covariance.dtype)
        ridge = (location_variance * self.regularization).clamp_min(1e-6)
        covariance = covariance + ridge[:, None, None] * identity
        cholesky = torch.linalg.cholesky(covariance)

        self.mean = mean
        self.precision = torch.cholesky_inverse(cholesky)

    @torch.no_grad()
    def anomaly_map(self, images: Tensor) -> Tensor:
        """Return input-resolution Mahalanobis anomaly scores in ``(B, 1, H, W)``."""
        if not self.is_fitted:
            raise RuntimeError("Call fit with healthy training images before scoring")

        features = self.extract_features(images.to(self.image_mean.device))
        batch_size, channels, height, width = features.shape
        location_features = features.permute(0, 2, 3, 1).reshape(
            batch_size, height * width, channels
        )
        difference = location_features - self.mean.unsqueeze(0)
        transformed = torch.einsum("bld,lde->ble", difference, self.precision)
        distances = (transformed * difference).sum(dim=-1).clamp_min(0).sqrt()
        anomaly_map = distances.reshape(batch_size, 1, height, width)
        return F.interpolate(
            anomaly_map, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
