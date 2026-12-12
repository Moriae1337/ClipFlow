"""Check palette representatives, coverage and input validation."""
import numpy as np
import pytest

from clipflow.application.sources.palette import measure_palette


@pytest.mark.parametrize("depth,dtype", [(8, np.uint8), (10, np.uint16)])
def test_shares_and_depth(depth, dtype):
    peak = (1 << depth) - 1
    rgb = np.array([[[0, 0, peak], [peak, 0, 0], [peak, 0, 0], [peak, 0, 0]]], dtype=dtype)
    assert measure_palette(rgb, bit_depth=depth) == [
        {"hex": "#FF0000", "share_pct": 75.0}, {"hex": "#0000FF", "share_pct": 25.0},
    ]


def test_one_color():
    rgb = np.full((1, 1, 3), 512, dtype=np.uint16)
    assert measure_palette(rgb, bit_depth=10) == [{"hex": "#808080", "share_pct": 100.0}]


def test_repeatable_ties():
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    result = measure_palette(rgb, bit_depth=8, colors=2)
    assert result[0]["hex"] == "#0000FF"
    assert measure_palette(rgb[:, ::-1], bit_depth=8, colors=2) == result


@pytest.mark.parametrize("count", [0, 9, True, 2.5])
def test_invalid_count(count):
    with pytest.raises(ValueError):
        measure_palette(np.zeros((2, 2, 3), dtype=np.uint8), bit_depth=8, colors=count)


@pytest.mark.parametrize("frame,depth", [
    (np.empty((0, 1, 3), dtype=np.uint8), 8),
    (np.zeros((2, 2, 4), dtype=np.uint8), 8),
    (np.zeros((2, 2, 3), dtype=np.uint8), 10),
    (np.zeros((2, 2, 3), dtype=np.float32), 8),
    (np.full((2, 2, 3), 1024, dtype=np.uint16), 10),
    (np.zeros((2, 2, 3), dtype=np.uint16), 12),
])
def test_invalid_frame(frame, depth):
    with pytest.raises(ValueError):
        measure_palette(frame, bit_depth=depth)
