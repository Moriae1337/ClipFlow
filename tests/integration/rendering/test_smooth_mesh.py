"""Test optional smooth interpolation at matched mesh targets."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.mesh_warp import MeshWarpEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(image, points, **opts):
    stack = EffectStack(effects=[MeshWarpEffect(points=points, **opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(image, stack, 0, frame_count=1)


def test_local_slope():
    y, x = np.mgrid[:181, :321]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    pts = [dict(row=2, column=2, dx=32 / 321, dy=-12 / 181)]
    a = warp(image, pts)
    np.testing.assert_array_equal(a, warp(image, pts, interpolation="bilinear"))
    b = warp(image, pts, interpolation="smooth")
    np.testing.assert_allclose(b[78, 192], image[90, 160], atol=0.03)
    outside = (abs(x - 160) > 321 / 4) | (abs(y - 90) > 181 / 4)
    np.testing.assert_array_equal(b[outside], image[outside])

    def jump(frame):
        return np.linalg.norm(np.diff(frame[78, 191:194, :2], n=2, axis=0))

    assert jump(b) < 0.5 * jump(a)


@pytest.mark.parametrize("shape", [(1, 1), (1, 19), (43, 1), (210, 120)])
def test_non_square(shape):
    a = np.random.default_rng(39).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    np.testing.assert_array_equal(warp(a, [], interpolation="smooth"), a)
    b = warp(a, [dict(row=1, column=2, dx=-0.07, dy=0.09)], rows=3, columns=6, interpolation="smooth")
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


def test_fold_between_nodes():
    pts = [dict(row=2, column=2, dx=0.18)]
    assert MeshWarpEffect(points=pts).interpolation == "bilinear"
    with pytest.raises(ValueError, match="Unsafe smooth"):
        MeshWarpEffect(points=pts, interpolation="smooth")


def test_mid_curve_safety():
    curve = dict(
        keys=[dict(at=0, value=0, outgoing=dict(value=0.24)), dict(at=1, value=0, incoming=dict(value=0.24))]
    )
    op = MeshWarpEffect(points=[dict(row=2, column=2, dx=curve)], interpolation="smooth")
    with pytest.raises(ValueError, match="Unsafe smooth"):
        op.sample(0.5, width=60, height=40)


def test_dense():
    a = np.ones((91, 121, 4), dtype=np.float32)
    pts = [
        dict(row=j, column=i, dx=0.01 * (-1) ** j, dy=0.01 * (-1) ** i)
        for j in range(1, 16)
        for i in range(1, 16)
    ]
    b = warp(a, pts, rows=17, columns=17, interpolation="smooth")
    np.testing.assert_allclose(b, 1, atol=1e-6)
