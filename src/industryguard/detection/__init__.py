"""Anomaly detector training and inference."""

from industryguard.detection.padim import PadimBaseline
from industryguard.detection.synthetic_unet import SyntheticAnomalyUNet

__all__ = ["PadimBaseline", "SyntheticAnomalyUNet"]
