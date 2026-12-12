"""Reproducible index splits for image datasets."""

import torch


def split_indices(
    length: int,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Return disjoint train and validation indices in a seeded random order."""
    if length < 2:
        raise ValueError("at least two samples are required for a train/validation split")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    if validation_fraction == 0:
        validation_count = 0
    else:
        validation_count = min(length - 1, max(1, round(length * validation_fraction)))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    return indices[validation_count:], indices[:validation_count]
