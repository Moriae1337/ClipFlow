"""Check procedural fills at pixel centers and across layer formats."""

import numpy as np
import pytest

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.picture.rendering.raster.stack_cpu import render_stack


def draw(effect, size=4):
    layer = np.zeros((size, size, 4), np.float32)
    layer[..., 3] = 1
    return render_stack(layer, EffectStack(effects=[effect]), 0, frame_count=1)[..., :3]


def test_ramps_and_coincident_pins():
    ramp = dict(kind="gradient_ramp", start_color="#000000", end_color="#FFFFFF")
    np.testing.assert_allclose(draw(ramp)[0, :, 0], [0.125, 0.375, 0.625, 0.875])
    np.testing.assert_array_equal(draw(dict(ramp, end_x=0)), 0)
    radial = draw(dict(ramp, shape="radial", start_x=0.5), 5)
    assert radial[2, 2, 0] == 0 and radial[0, 2, 0] == radial[2, 0, 0] > 0
    pins = dict(
        kind="four_color_gradient", x1=0.25, y1=0.25, x2=0.25, y2=0.25, color1="#FF0000", color2="#0000FF"
    )
    np.testing.assert_array_equal(draw(pins, 2)[0, 0], [0.5, 0, 0.5])


def test_cells_and_rotation():
    cells = dict(cell_width=0.5, cell_height=0.5)
    check = dict(kind="checkerboard", color1="#000000", color2="#FFFFFF", **cells)
    expected = np.repeat(np.repeat([[0, 1], [1, 0]], 2, 0), 2, 1)
    np.testing.assert_array_equal(draw(check)[..., 0], expected)
    np.testing.assert_array_equal(draw(dict(check, angle_deg=90))[..., 0], 1 - expected)
    grid = dict(kind="grid", line_width=0.25, center_x=0.125, center_y=0.125, **cells)
    np.testing.assert_array_equal(draw(grid)[..., 0], [[1, 1, 1, 1], [1, 0, 1, 0]] * 2)
    np.testing.assert_array_equal(draw(dict(grid, line_width=0)), 0)
    with pytest.raises(ValueError, match="cell_width"):
        draw(dict(check, cell_width=0))
