"""Exercise optics projection, coverage and stack validation."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack, OpticsEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[OpticsEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


@pytest.mark.parametrize("fov", [60, 100, 130, 160])
def test_projection(fov):
    y, x = np.mgrid[:91, :161]
    a = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    b = warp(a, fov_deg=fov, edge="transparent")
    c = warp(a, fov_deg=fov, mode="reverse", edge="transparent")
    np.testing.assert_array_equal(b[45, 80], a[45, 80])
    np.testing.assert_array_equal(c[45, 80], a[45, 80])
    np.testing.assert_allclose(b[..., 3], 1)
    assert b[45, 100, 0] < 100 < c[45, 100, 0]
    assert warp(a, fov_deg=fov, compensation=0, edge="transparent")[0, 0, 3] < 1


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (17, 31)])
def test_identity_edges(shape):
    a = np.random.default_rng(34).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    for mode in ("fisheye", "reverse"):
        np.testing.assert_array_equal(warp(a, mode=mode, fov_deg=0), a)
        for edge in ("mirror", "repeat", "transparent"):
            b = warp(a, mode=mode, fov_deg=160, center_x=0, center_y=0.65, edge=edge)
            assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize(
    "opts",
    [
        dict(fov_deg=-1),
        dict(fov_deg=161),
        dict(compensation=1.1),
        dict(mode="lens"),
        dict(center_x=-0.1),
        dict(center_y=float("nan")),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        OpticsEffect(**opts)


def test_animated():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    s = OpticsEffect(center_x=curve, center_y=curve, compensation=curve, fov_deg=curve).sample(
        0.5, width=80, height=40
    )
    assert (s.x_px, s.y_px, s.compensation, s.fov_deg) == pytest.approx((39.5, 19.5, 0.5, 0.5))
    bad = OpticsEffect(
        fov_deg=dict(
            keys=[
                dict(at=0, value=80, outgoing=dict(value=240)),
                dict(at=1, value=80, incoming=dict(value=240)),
            ]
        )
    )
    with pytest.raises(ValueError, match="fov_deg"):
        bad.sample(0.5, width=80, height=40)
