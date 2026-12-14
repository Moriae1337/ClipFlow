"""Exercise radial propagation on premultiplied layers."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, RippleEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[RippleEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("phase", [-0.25, 0, 0.25])
def test_travel(phase):
    y, x = np.mgrid[:121, :161]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    opts = dict(wavelength=20 / 121, radius=56 / 121, amplitude=2 / 121)
    a = warp(image, phase=phase, **opts)
    np.testing.assert_array_equal(a, warp(image, phase=phase + 1, **opts))
    outside = np.hypot(x - 80, y - 60) >= 56
    np.testing.assert_array_equal(a[outside], image[outside])
    np.testing.assert_array_equal(a[60, 80], image[60, 80])
    crest = 25 + int(phase * 20)
    assert a[60, 80 + crest, 0] == pytest.approx(80 + crest - 2)
    assert a[60 - crest, 80, 1] == pytest.approx(60 - crest + 2)


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (24, 32)])
def test_edges(shape):
    a = np.random.default_rng(33).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for kwargs in [dict(radius=0), dict(amplitude=0), dict(radius=1e-60)]:
        np.testing.assert_array_equal(warp(a, **kwargs), a)
    for edge in ("mirror", "repeat", "transparent"):
        b = warp(a, center_x=0.03, center_y=0.05, edge=edge, amplitude=-0.1, radius=2)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize(
    "opts",
    [
        dict(radius=-1),
        dict(amplitude=1.1),
        dict(wavelength=0),
        dict(phase=float("nan")),
        dict(center_x=-0.1),
        dict(center_y=2),
        dict(edge="bad"),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        RippleEffect(**opts)


def test_curves():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    op = RippleEffect(
        **dict.fromkeys(("center_x", "center_y", "amplitude", "radius", "phase", "wavelength"), curve)
    )
    s = op.sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.radius_px, s.amplitude_px, s.phase, s.wavelength_px) == pytest.approx(
        (39.5, 19.5, 20, 20, 0.5, 20)
    )
    bad = RippleEffect(
        wavelength=dict(
            keys=[
                dict(at=0, value=0.1, outgoing=dict(value=-1)),
                dict(at=1, value=0.1, incoming=dict(value=-1)),
            ]
        )
    )
    with pytest.raises(ValueError, match="wavelength"):
        bad.sample(0.5, width=80, height=40)
