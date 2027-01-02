"""Exercise FP32 vision acceptance with known projection errors."""

import json
import math

import numpy as np
import pytest

from examples.skycua import parity


def _features() -> tuple[parity.Features, parity.Features]:
    reference: parity.Features = {
        key: np.ones((15, 2048), np.float32)
        for key in ("landscape", "portrait")
    }
    actual = {key: value[None].copy() for key, value in reference.items()}
    return reference, actual


def test_single_feature_error() -> None:
    """Match analytical RMS and cosine for one changed embedding element."""
    reference, actual = _features()
    shift = 2**-10
    actual["portrait"][0, 7, 41] += shift
    scores = parity.assess(reference, actual)
    size = 15 * 2048
    cosine = (size + shift) / math.sqrt(size * (size + 2 * shift + shift**2))
    assert scores["landscape_rms"] == 0
    assert scores["portrait_max_abs"] == shift
    assert scores["portrait_rms"] == pytest.approx(shift / math.sqrt(size))
    assert scores["portrait_relative_rms"] == pytest.approx(
        scores["portrait_rms"]
    )
    assert scores["portrait_cosine"] == pytest.approx(cosine, abs=1e-14)


def test_both_bounds(capsys: pytest.CaptureFixture[str]) -> None:
    """Record peak-only and RMS-only violations before rejecting the run."""
    reference, actual = _features()
    actual["landscape"][0, 0, 0] += 2**-8
    actual["portrait"] += 2**-12
    with pytest.raises(ValueError, match="landscape, portrait"):
        parity.assess(reference, actual)
    scores = json.loads(capsys.readouterr().out.removeprefix("VISION_PARITY "))
    assert scores["landscape_max_abs"] == 2**-8
    assert scores["landscape_relative_rms"] < 1e-4
    assert scores["portrait_max_abs"] < 2e-3
    assert scores["portrait_relative_rms"] == 2**-12


def test_projected_shape_and_values() -> None:
    """Reject transposed outputs, nonfinite elements and undefined cosine."""
    reference, actual = _features()
    portrait = actual["portrait"]
    actual["portrait"] = portrait.swapaxes(1, 2)
    with pytest.raises(ValueError, match="projected shapes"):
        parity.assess(reference, actual)
    actual["portrait"] = portrait
    portrait[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        parity.assess(reference, actual)
    portrait.fill(0)
    with pytest.raises(ValueError, match="zero-norm"):
        parity.assess(reference, actual)
