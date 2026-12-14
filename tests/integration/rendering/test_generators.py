"""Check procedural fills at pixel centers and across layer formats."""

import numpy as np
import pytest

from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.blend import _encode
from clipflow.rendering.stack_cpu import render_stack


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


@pytest.mark.parametrize("kind", ["gradient_ramp", "four_color_gradient", "grid", "checkerboard"])
def test_generator_coverage_and_timing(kind):
    a = np.random.default_rng(56).random((13, 17, 4), dtype=np.float32)
    a[0] = 0
    a[..., :3] *= a[..., 3:]
    original = a.copy()
    stack = EffectStack(effects=[dict(kind=kind)])
    out = render_stack(a, stack, 0, frame_count=1)
    np.testing.assert_array_equal(out[..., 3], a[..., 3])
    np.testing.assert_array_equal(out[0], 0)
    np.testing.assert_array_equal(a, original)

    def encode(x, space):
        alpha = x[..., 3:]
        rgb = np.divide(x[..., :3], alpha, out=np.zeros_like(x[..., :3]), where=alpha > 0)
        return np.concatenate((_encode(rgb, space) * alpha, alpha), axis=2)

    for space in ("bt601", "bt709"):
        yuv = render_stack(encode(a, space), stack, 0, frame_count=1, yuv=True, matrix=space)
        np.testing.assert_allclose(yuv, encode(out, space), atol=0.002)
    program = EffectProgram(
        frames=2,
        rate=dict(numerator=30000, denominator=1001),
        steps=[dict(effects=stack.effects, windows=[dict(index=0, start=1, end=2, mix=0.5)])],
    )
    assert EffectProgram.model_validate_json(program.model_dump_json()) == program
    np.testing.assert_array_equal(render_program(a, program, 0), a)
    np.testing.assert_allclose(render_program(a, program, 1), 0.5 * a + 0.5 * out, atol=1e-6)
