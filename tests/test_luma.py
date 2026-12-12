"""Check luma measurement units, boundaries and unsupported inputs."""
import json

import numpy as np
import pytest

from clipflow.application.sources.luma import measure_luma


@pytest.mark.parametrize("depth,low,high", [(8, 16, 235), (10, 64, 940)])
def test_nominal_range(depth, low, high):
    y = np.array([[low - 1, low, high, high + 1]], dtype=np.uint16)
    result = measure_luma(y, bit_depth=depth, color_range="tv")
    assert result["below_pct"] == result["above_pct"] == 25
    levels = result["nominal_pct"]
    assert levels["min"] < 0 and levels["max"] > 100
    assert levels["mean"] == levels["p50"] == 50
    assert levels["p01"] < 0 and levels["p99"] > 100
    endpoints = measure_luma(y[:, 1:3], bit_depth=depth, color_range="tv")["nominal_pct"]
    assert (endpoints["min"], endpoints["max"]) == (0, 100)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("depth", [8, 10])
def test_full_and_unknown(depth):
    y = np.array([[0, 2 ** depth - 1]], dtype=np.uint16)
    full = measure_luma(y, bit_depth=depth, color_range="pc")
    assert full["nominal_pct"]["p01"] == pytest.approx(1)
    assert full["nominal_pct"]["p99"] == pytest.approx(99)
    assert full["below_pct"] == full["above_pct"] == 0
    for tag in (None, "unknown"):
        missing = measure_luma(y, bit_depth=depth, color_range=tag)
        assert missing["codes"] == full["codes"]
        assert missing["nominal_pct"] is missing["below_pct"] is missing["above_pct"] is None


@pytest.mark.parametrize("plane,depth", [
    (np.empty((0, 2), dtype=np.uint8), 8), (np.zeros((1, 1, 3), dtype=np.uint8), 8),
    (np.array([[1024]], dtype=np.uint16), 10), (np.array([[256]], dtype=np.uint16), 8),
    (np.array([[1.0]]), 8), (np.array([[1]], dtype=np.uint8), 12),
    (np.array([[1]], dtype=np.uint8), 10),
])
def test_invalid_plane(plane, depth):
    with pytest.raises(ValueError):
        measure_luma(plane, bit_depth=depth, color_range="tv")
