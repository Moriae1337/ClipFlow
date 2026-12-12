"""Check full-range RGB channel statistics and input validation."""
import json

import numpy as np
import pytest

from clipflow.application.sources.rgb import measure_rgb


@pytest.mark.parametrize("depth,dtype", [(8, np.uint8), (10, np.uint16)])
def test_channel_order_and_exact_endpoints(depth, dtype):
    maximum = (1 << depth) - 1
    rgb = np.array([[[0, 1, maximum], [0, maximum - 1, maximum]],
                    [[0, maximum, 1], [maximum, maximum, 0]]], dtype=dtype)
    result = measure_rgb(rgb, bit_depth=depth)
    assert result == {
        "R": {"mean": maximum / 4, "black_pct": 75, "white_pct": 25},
        "G": {"mean": 3 * maximum / 4, "black_pct": 0, "white_pct": 50},
        "B": {"mean": (2 * maximum + 1) / 4, "black_pct": 25, "white_pct": 50},
    }
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("depth,dtype", [(8, np.uint8), (10, np.uint16)])
def test_equal_means_can_hide_endpoints(depth, dtype):
    maximum = (1 << depth) - 1
    mid = maximum // 2
    frame = np.array([[[mid, 1, 2], [mid + 1, 1, 2]]], dtype=dtype)
    before = measure_rgb(frame, bit_depth=depth)
    frame[0, :, 0] = [0, maximum]
    after = measure_rgb(frame, bit_depth=depth)
    assert before["R"] == {"mean": maximum / 2, "black_pct": 0, "white_pct": 0}
    assert after["R"] == {"mean": maximum / 2, "black_pct": 50, "white_pct": 50}
    assert before["G"] == after["G"] and before["B"] == after["B"]


@pytest.mark.parametrize("frame,depth", [
    (np.empty((0, 2, 3), dtype=np.uint8), 8),
    (np.zeros((2, 3), dtype=np.uint8), 8),
    (np.zeros((1, 2, 4), dtype=np.uint8), 8),
    (np.zeros((1, 1, 3), dtype=np.float32), 8),
    (np.array([[[-1, 0, 0]]], dtype=np.int16), 8),
    (np.zeros((1, 1, 3), dtype=np.uint8), 10),
    (np.array([[[256, 0, 0]]], dtype=np.uint16), 8),
    (np.array([[[0, 0, 1024]]], dtype=np.uint16), 10),
    (np.zeros((1, 1, 3), dtype=np.uint16), 12),
    (np.zeros((1, 1, 3), dtype=np.uint8), 8.0),
])
def test_invalid_frame(frame, depth):
    with pytest.raises(ValueError):
        measure_rgb(frame, bit_depth=depth)
