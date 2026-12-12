"""Metrics for image-level and pixel-level anomaly detection."""

import torch
from torch import Tensor


def binary_auroc(targets: Tensor, scores: Tensor) -> float:
    """Compute exact binary AUROC using average ranks for tied scores."""
    targets = targets.detach().reshape(-1).to(device="cpu", dtype=torch.bool)
    scores = scores.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    if targets.numel() != scores.numel():
        raise ValueError("targets and scores must contain the same number of elements")
    if targets.numel() == 0:
        raise ValueError("AUROC is undefined for empty inputs")
    if not torch.isfinite(scores).all():
        raise ValueError("scores must all be finite")

    positive_count = targets.sum().item()
    negative_count = targets.numel() - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUROC requires at least one positive and one negative target")

    sorted_scores, order = scores.sort()
    sorted_targets = targets[order].to(torch.float64)
    _, group_indices, group_counts = torch.unique_consecutive(
        sorted_scores, return_inverse=True, return_counts=True
    )
    positive_per_group = torch.zeros(group_counts.numel(), dtype=torch.float64)
    positive_per_group.scatter_add_(0, group_indices, sorted_targets)
    average_ranks = group_counts.cumsum(0).to(torch.float64) - (group_counts - 1) / 2
    positive_rank_sum = (average_ranks * positive_per_group).sum()

    positive_count = float(positive_count)
    negative_count = float(negative_count)
    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2
    ).item() / (positive_count * negative_count)
