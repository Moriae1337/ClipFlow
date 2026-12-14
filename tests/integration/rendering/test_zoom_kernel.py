"""Verify zoom sampling across aspect ratios and alpha boundaries."""

import numpy as np
import pytest

from clipflow.rendering.zoom import zoom_blur


@pytest.mark.parametrize("size", [(1, 1), (41, 63), (63, 41)])
@pytest.mark.parametrize("center", [(0, 0), (.5, .5), (1, 1)])
def test_zoom_alpha(size, center):
    layer = np.zeros((*size, 4), np.float32)
    h, w = size
    layer[h // 2, w // 2] = (1, .5, 0, 1)
    before = layer.copy()
    assert zoom_blur(layer, 0, *center) is layer
    out = zoom_blur(layer, .75, *center)
    np.testing.assert_array_equal(layer, before)
    np.testing.assert_array_equal(out[..., 0], out[..., 3])
    np.testing.assert_array_equal(out[..., 1], .5 * out[..., 3])
    assert 0 <= out.min() <= out.max() <= 1
    if center == (.5, .5):
        assert out[h // 2, w // 2, 3] == 1
    elif h > 1:
        assert 0 < out[h // 2, w // 2, 3] < 1


def test_zoom_extends_outward_from_center():
    rgb = np.zeros((41, 61, 3), np.float32)
    rgb[20, 42] = 1
    out = zoom_blur(rgb, .5, .5, .5)
    assert out[20, 48, 0] > 0
    assert not out[:, :42].any()
