"""Check local mesh edits, topology and premultiplied resampling."""

import numpy as np
import pytest

from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.mesh_warp import MeshWarpEffect
from clipflow.rendering.stack_cpu import render_stack


def warp(a, points, **opts):
    stack = EffectStack(effects=[MeshWarpEffect(points=points, **opts)])
    assert EffectStack.model_validate_json(stack.model_dump_json()) == stack
    return render_stack(a, stack, 0, frame_count=1)


def test_center_locality():
    y, x = np.mgrid[:181, :321]
    image = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    np.testing.assert_array_equal(warp(image, []), image)
    b = warp(image, [dict(row=2, column=2, dx=32 / 321, dy=-12 / 181)])
    np.testing.assert_allclose(b[78, 192], image[90, 160], atol=1e-4)
    outside = (abs(x - 160) > 321 / 4) | (abs(y - 90) > 181 / 4)
    np.testing.assert_array_equal(b[outside], image[outside])


@pytest.mark.parametrize("shape", [(1, 1), (1, 11), (19, 1), (48, 80), (321, 103)])
def test_rectangular_grid(shape):
    a = np.random.default_rng(38).random((*shape, 4), dtype=np.float32)
    a[..., :3] *= a[..., 3:]
    b = warp(
        a,
        [dict(row=1, column=2, dx=-0.1, dy=0.1), dict(row=1, column=3, dx=0.05, dy=-0.08)],
        rows=3,
        columns=6,
    )
    assert np.isfinite(b).all() and np.all(b[..., :3] <= b[..., 3:])


@pytest.mark.parametrize(
    "opts",
    [
        dict(rows=2),
        dict(columns=18),
        dict(points=[dict(row=0, column=1)]),
        dict(points=[dict(row=1, column=4)]),
        dict(points=[dict(row=1, column=2)] * 2),
        dict(points=[dict(row=2, column=2, dx=0.25)]),
        dict(points=[dict(row=2, column=2, dx=0.14, dy=0.14)]),
        dict(points=[dict(row=1, column=1, dy=float("nan"))]),
    ],
)
def test_invalid_mesh(opts):
    with pytest.raises(ValueError):
        MeshWarpEffect(**opts)


def test_intermediate_fold():
    curve = dict(
        keys=[dict(at=0, value=0, outgoing=dict(value=0.4)), dict(at=1, value=0, incoming=dict(value=0.4))]
    )
    op = MeshWarpEffect(points=[dict(row=2, column=2, dx=curve)])
    with pytest.raises(ValueError, match="Folded"):
        op.sample(0.5, width=60, height=40)


def test_dense_grid():
    y, x = np.mgrid[:65, :97]
    a = np.stack([x, y, x * 0, x * 0 + 1], axis=-1).astype(np.float32)
    pts = [
        dict(row=j, column=i, dx=0.01 * (-1) ** j, dy=0.01 * (-1) ** i)
        for j in range(1, 16)
        for i in range(1, 16)
    ]
    b = warp(a, pts, rows=17, columns=17)
    np.testing.assert_allclose(b[..., 3], 1)
    assert np.max(abs(b - a)) < 1.01
