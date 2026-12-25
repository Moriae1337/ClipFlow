"""Exercise edge geometry, raster phase and optical coverage."""

import numpy as np

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.picture.rendering.raster.stack_cpu import render_stack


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
