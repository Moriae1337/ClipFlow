"""Exercise edge geometry, raster phase and optical coverage."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.blend import _encode
from clipflow.rendering.stack_cpu import render_stack


def draw(a, kind, **params):
    return render_stack(a, EffectStack(effects=[dict(kind=kind, **params)]), 0, frame_count=1)


def test_edge_and_relief_direction():
    a = np.zeros((5, 8, 4), np.float32)
    a[..., 3] = 1
    a[:, 4:, :3] = 1
    np.testing.assert_array_equal(draw(a, "find_edges", smooth=0)[2, :, 0], [0, 0, 0, 1, 1, 0, 0, 0])
    front = draw(a, "emboss", angle_deg=0, smooth=0)
    back = draw(a, "emboss", angle_deg=180, smooth=0)
    np.testing.assert_array_equal(front[2, :, 0], [0.5, 0.5, 0.5, 1, 1, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(front[..., :3] + back[..., :3], 1)
    ink = draw(a, "cartoon", smooth=0, ink=1, tint="#FF0000")
    np.testing.assert_array_equal(ink[2, 4], [1, 0, 0, 1])


def test_pixel_sort_runs_and_coverage():
    a = np.ones((1, 8, 4), np.float32)
    a[0, :, :3] = np.array([0.9, 0.8, 0.1, 0.7, 0.5, 0, 0.4, 0.3])[:, None]
    a[0, 1] *= 0.5
    a[0, 5] = 0
    out = draw(a, "pixel_sort")
    np.testing.assert_allclose(out[0, :, 0], [0.8, 0.45, 0.1, 0.5, 0.7, 0, 0.3, 0.4])
    np.testing.assert_array_equal(out[..., 3], a[..., 3])
    back = draw(out.swapaxes(0, 1), "pixel_sort", axis="y", invert=True)
    np.testing.assert_allclose(back.swapaxes(0, 1), a)
    assert draw(a, "pixel_sort", mix=0) is a


def test_scanline_phase_and_bypass():
    a = np.ones((5, 3, 4), np.float32)
    np.testing.assert_array_equal(draw(a, "scanlines", period=2, intensity=1)[..., 0, 0], [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(
        draw(a, "scanlines", period=2, intensity=1, phase=0.5)[..., 0, 0], [1, 0, 1, 0, 1]
    )
    assert draw(a, "scanlines", intensity=0) is a
    with pytest.raises(ValueError, match="period"):
        draw(a, "scanlines", period=1)


@pytest.mark.parametrize("kind", ["find_edges", "emboss", "scanlines", "cartoon", "chromatic_blur", "edge_glow"])
def test_style_coverage_and_matrices(kind):
    a = np.random.default_rng(60).random((12, 19, 4), dtype=np.float32)
    a[:3] = 0
    a[..., :3] *= a[..., 3:]
    original = a.copy()
    stack = EffectStack(effects=[dict(kind=kind)])
    out = render_stack(a, stack, 0, frame_count=1)
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(out[..., 3], a[..., 3])
    np.testing.assert_array_equal(out[:3], 0)

    def encode(x, space):
        alpha = x[..., 3:]
        rgb = np.divide(x[..., :3], alpha, out=np.zeros_like(x[..., :3]), where=alpha > 0)
        return np.concatenate((_encode(rgb, space) * alpha, alpha), axis=2)

    for space in ("bt601", "bt709"):
        yuv = render_stack(encode(a, space), stack, 0, frame_count=1, yuv=True, matrix=space)
        np.testing.assert_allclose(yuv, encode(out, space), atol=0.002)
