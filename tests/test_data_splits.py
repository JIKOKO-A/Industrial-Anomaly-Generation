import pytest

from industryguard.data import split_indices


def test_split_indices_are_reproducible_disjoint_and_complete() -> None:
    first_train, first_validation = split_indices(20, validation_fraction=0.25, seed=7)
    second_train, second_validation = split_indices(
        20, validation_fraction=0.25, seed=7
    )

    assert (first_train, first_validation) == (second_train, second_validation)
    assert set(first_train).isdisjoint(first_validation)
    assert set(first_train) | set(first_validation) == set(range(20))
    assert len(first_validation) == 5


def test_split_indices_support_full_training_mode() -> None:
    train_indices, validation_indices = split_indices(
        20,
        validation_fraction=0,
        seed=7,
    )

    assert set(train_indices) == set(range(20))
    assert validation_indices == []


@pytest.mark.parametrize(
    ("length", "validation_fraction", "seed"),
    [(1, 0.2, 0), (5, 1, 0), (5, 0.2, -1)],
)
def test_split_indices_reject_invalid_inputs(
    length: int,
    validation_fraction: float,
    seed: int,
) -> None:
    with pytest.raises(ValueError):
        split_indices(length, validation_fraction, seed)
