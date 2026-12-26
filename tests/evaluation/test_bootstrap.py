"""Paired bootstrap sampling on interleaved, unequal strata."""

import numpy as np
import pytest

from minifield_training.evaluation import bootstrap


def test_cluster_order() -> None:
    """Draw the alphabetically first group first, preserving column order."""
    weights = bootstrap.cluster_draws(
        ["b", "a", "b", "a", "b", "c"], draws=7, seed=43
    )
    rng = np.random.default_rng(43)
    expected_a = rng.multinomial(2, [0.5, 0.5], size=7)
    expected_b = rng.multinomial(3, [1 / 3] * 3, size=7)
    np.testing.assert_array_equal(weights[:, [1, 3]], expected_a)
    np.testing.assert_array_equal(weights[:, [0, 2, 4]], expected_b)
    np.testing.assert_array_equal(weights[:, 5], np.ones(7))
    assert weights.dtype == np.int64


@pytest.mark.parametrize(("labels", "draws"), [([], 2), (["a"], 0)])
def test_empty_plan(labels: list[str], draws: int) -> None:
    """Empty inputs can't define an empirical sampling distribution."""
    with pytest.raises(ValueError):
        bootstrap.cluster_draws(labels, draws=draws, seed=43)
