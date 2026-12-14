"""Verify wave geometry, animated bounds and render-stack integration."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, WaveWarpEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **kwargs):
    op = WaveWarpEffect(**kwargs)
    stack = EffectStack(effects=[op])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize(
    "shape,values",
    [
        ("sine", [0, 1, 0, -1]),
        ("triangle", [0, 1, 0, -1]),
        ("square", [1, 1, -1, -1]),
        ("sawtooth", [-1, -0.5, 0, 0.5]),
    ],
)
def test_quarters(shape, values):
    y, x = np.mgrid[:32, :48]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    params = dict(shape=shape, wavelength=0.5, amplitude=0.125)
    a = warp(image, **params)
    np.testing.assert_array_equal(16 - a[16, :16:4, 1], 4 * np.array(values))
    np.testing.assert_array_equal(a, warp(image, phase=1, **params))
    np.testing.assert_array_equal(a, warp(image, direction_deg=360, **params))
    b = warp(image, direction_deg=90, **params)
    np.testing.assert_array_equal(b[:16:4, 16, 0] - 16, 4 * np.array(values))
    np.testing.assert_array_equal(b[..., 1], image[..., 1])
    np.testing.assert_array_equal(warp(image, phase=0.25, **params)[16, 4:20, 1], a[16, :16, 1])


@pytest.mark.parametrize("size", [(1, 1), (1, 12), (24, 36)])
def test_edges(size):
    image = np.random.default_rng(30).random((*size, 4), dtype=np.float32)
    np.testing.assert_array_equal(warp(image, amplitude=0), image)
    result = warp(image, amplitude=-0.25, phase=0.25, direction_deg=45, pin_edges=0.2, edge="transparent")
    np.testing.assert_array_equal(result[[0, -1]], image[[0, -1]])
    np.testing.assert_array_equal(result[:, [0, -1]], image[:, [0, -1]])


@pytest.mark.parametrize(
    "opts",
    [
        dict(wavelength=0),
        dict(amplitude=1.01),
        dict(shape="other"),
        dict(pin_edges=-0.1),
        dict(phase=float("inf")),
    ],
)
def test_limits(opts):
    with pytest.raises(ValueError):
        WaveWarpEffect(**opts)


def test_curves():
    curve = dict(
        keys=[dict(at=0, value=0.1, outgoing=dict(value=-1)), dict(at=1, value=0.1, incoming=dict(value=-1))]
    )
    op = WaveWarpEffect(wavelength=curve)
    with pytest.raises(ValueError, match="wavelength"):
        op.sample(0.5, width=64, height=32)
    other = WaveWarpEffect(amplitude=curve, phase=curve, direction_deg=curve)
    sample = other.sample(0.5, width=64, height=32)
    assert sample.y_px < 0 and 0 < sample.wave.phase < 1
