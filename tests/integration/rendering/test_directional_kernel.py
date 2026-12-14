"""Check directional sampling on opaque and premultiplied layers."""

import numpy as np
import pytest

from clipflow.rendering.directional import directional_blur


@pytest.mark.parametrize("angle", [0, 45, 90, -35])
def test_line_preserves_alpha_and_rgb(angle):
    layer = np.zeros((40, 60, 4), np.float32)
    layer[20, 30] = (1, .5, 0, 1)
    assert directional_blur(layer, 0, angle) is layer
    out = directional_blur(layer, .3, angle)
    np.testing.assert_array_equal(out[..., 0], out[..., 3])
    np.testing.assert_array_equal(out[..., 1], out[..., 3] * .5)
    assert 0 < out[20, 30, 3] < 1
    y, x = np.nonzero(out[..., 3])
    assert bool(np.ptp(x)) == (angle != 90)
    assert bool(np.ptp(y)) == (angle != 0)
    if angle == 45:
        assert np.corrcoef(x, y)[0, 1] > .95
