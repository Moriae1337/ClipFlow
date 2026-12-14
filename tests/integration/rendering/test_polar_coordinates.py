"""Check angular continuity, interpolation and polar geometry."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.polar_coordinates import PolarCoordinatesEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, **opts):
    stack = EffectStack(effects=[PolarCoordinatesEffect(**opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


def test_cardinal_and_seam():
    y, x = np.mgrid[:101, :101]
    a = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    b = warp(a)
    np.testing.assert_array_equal(b[50, 50], a[0, 0])
    assert b[30, 50, 0] == pytest.approx(50)
    assert b[50, 70, 0] == pytest.approx(24.75, abs=0.02)
    assert b[70, 50, 0] == pytest.approx(50)
    assert b[50, 30, 0] == pytest.approx(75.25, abs=0.02)
    assert b[50, 70, 1] == pytest.approx(39.5)
    assert b[0, 0, 3] == 0
    assert warp(a, rotation_deg=90)[70, 50, 0] == pytest.approx(24.75, abs=0.02)


@pytest.mark.parametrize("mode", ["wrap", "unwrap"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (9, 1), (32, 48)])
def test_edges(mode, shape):
    a = np.random.default_rng(37).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp(a, mode=mode, amount=0), a)
    np.testing.assert_array_equal(warp(a, mode=mode, rotation_deg=-30), warp(a, mode=mode, rotation_deg=330))
    for edge in ("mirror", "repeat", "transparent"):
        b = warp(a, mode=mode, center_x=0, center_y=0.1, edge=edge, radius=0.005, amount=0.6)
        assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize(
    "opts",
    [
        dict(radius=0),
        dict(amount=1.1),
        dict(center_x=-0.2),
        dict(rotation_deg=float("inf")),
        dict(mode="bad"),
    ],
)
def test_invalid(opts):
    with pytest.raises(ValueError):
        PolarCoordinatesEffect(**opts)


def test_animated():
    curve = dict(keys=[dict(at=0, value=0.25), dict(at=1, value=0.75)])
    s = PolarCoordinatesEffect(
        center_x=curve, center_y=curve, amount=curve, radius=curve, rotation_deg=curve
    ).sample(0.5, width=80, height=40)
    assert (s.x_px, s.y_px, s.amount, s.radius_px, s.rotation) == pytest.approx(
        (39.5, 19.5, 0.5, 20, 0.5 / 360)
    )
    op = PolarCoordinatesEffect(
        radius=dict(
            keys=[
                dict(at=0, value=0.1, outgoing=dict(value=-1)),
                dict(at=1, value=0.1, incoming=dict(value=-1)),
            ]
        )
    )
    with pytest.raises(ValueError, match="radius"):
        op.sample(0.5, width=80, height=40)


@pytest.mark.parametrize("edge", ["repeat", "mirror"])
def test_tiny_radius_many_periods(edge):
    y, x = np.mgrid[:401, :401]
    image = np.stack([x, y, y * 0, y * 0 + 1], axis=-1).astype(np.float32)
    b = warp(image, radius=0.005, edge=edge)
    # At the rightmost pixel the radial coordinate is 39999.5.
    expected = 39999.5 % 401 if edge == "repeat" else 801 - 39999.5 % 802
    assert b[200, 400, 1] == pytest.approx(expected, abs=0.02)
