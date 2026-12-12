"""Check chroma magnitudes and bit-depth scaling."""
import json

import numpy as np
import pytest

from clipflow.application.sources.chroma import measure_chroma


@pytest.mark.parametrize("depth,scale", [(8, 1), (10, 4)])
def test_chroma_scale(depth, scale):
    u = np.array([[128, 125, 134]], dtype=np.uint16) * scale
    v = np.array([[128, 132, 120]], dtype=np.uint16) * scale
    result = measure_chroma(u, v, bit_depth=depth)
    assert result["codes_8bit"] == {"mean": 5.0, "p50": 5.0, "p90": 9.0}
    assert result["codes"]["mean"] == 5 * scale
    json.dumps(result, allow_nan=False)


def test_unsigned_samples_below_neutral():
    u = np.array([[128, 128]], dtype=np.uint8)
    assert measure_chroma(u, u, bit_depth=8)["codes"]["mean"] == 0
    assert measure_chroma(u, u - 100, bit_depth=8)["codes"]["mean"] == 100


@pytest.mark.parametrize("plane,depth", [
    (np.empty((0, 1), dtype=np.uint8), 8), (np.zeros((1, 1, 3), dtype=np.uint8), 8),
    (np.array([[1024]], dtype=np.uint16), 10), (np.array([[256]], dtype=np.uint16), 8),
    (np.array([[0.0]]), 8), (np.array([[1]], dtype=np.uint8), 10),
    (np.array([[0]], dtype=np.uint16), 12),
])
def test_invalid_chroma(plane, depth):
    with pytest.raises(ValueError):
        measure_chroma(plane, plane, bit_depth=depth)


def test_mismatched_planes():
    u = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        measure_chroma(u, u[:1], bit_depth=8)
