"""Stratified bootstrap weights for paired cluster-level measurements."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def cluster_draws(
    strata: Sequence[str], *, draws: int, seed: int
) -> NDArray[np.int64]:
    """Sample whole clusters with replacement within each stratum.

    Supply one stratum label per cluster in measurement order. Columns retain
    that order. Each row sums to the original cluster count in every stratum.
    A single random stream visits the strata in sorted label order.
    """
    labels = np.asarray(strata)
    if (
        labels.ndim != 1
        or labels.dtype.kind != "U"
        or not labels.size
        or draws < 1
    ):
        raise ValueError("Expected clusters and a positive number of draws")
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, labels.size), np.int64)
    for label in np.unique(labels):
        selected = labels == label
        n = int(selected.sum())
        weights[:, selected] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return weights
