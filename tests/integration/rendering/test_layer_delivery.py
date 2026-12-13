"""Check composition controls on small prepared sources."""

import numpy as np

from clipflow.contracts.effect_stack import EffectStack
from clipflow.rendering.stack_cpu import render_stack


def test_clear_cutout_edges_preserve_default_reflection():
    image = np.zeros((2, 8, 4), np.float32)
    image[:, 1:3] = 1
    shift = {"offset_x": 0.25}
    plain = EffectStack(effects=[{"kind": "transform", **shift}])
    clear = EffectStack(effects=[{"kind": "motion_tile", "mode": "transparent", "transform": shift}])
    assert render_stack(image, plain, 0, frame_count=1)[0, 0, 3] == 1
    result = render_stack(image, clear, 0, frame_count=1)
    np.testing.assert_array_equal(result[0, :, 3], [0, 0, 0, 1, 1, 0, 0, 0])
