"""Verify optical component isolation and causal motion sampling."""


import numpy as np
import pytest

from clipflow.core.contracts.effects.transition import Transition
from clipflow.picture.rendering.compositor import render_transition_frame


def test_light_wrap_two_inputs():
    args = dict(after_clip=0, duration_frames=2, light_wrap=dict(radius=0.06, intensity=1))
    with pytest.raises(ValueError, match="over"):
        Transition(**args)
    step = Transition(**args, mode="over")
    window = step.window(left_start=0, left_end=2, right_start=2, right_end=4, left_tail=1, right_head=1)
    bg = np.zeros((32, 32, 4), np.float32)
    bg[..., 0] = bg[..., 3] = 1
    fg = np.zeros_like(bg)
    fg[:, 8:24, 3] = 1

    def read(index, position):
        return (bg, fg)[index]

    out = render_transition_frame(step, window, 2, read)
    assert out[16, 8, 0] > 0.1 and out[16, 16, 0] < 0.001
    np.testing.assert_array_equal(out[..., 3], 1)
    fg[..., 3] = 1
    np.testing.assert_array_equal(render_transition_frame(step, window, 2, read), fg)
