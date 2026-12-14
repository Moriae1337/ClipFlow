"""Verify optical component isolation and causal motion sampling."""

from contextlib import closing

import numpy as np
import pytest

from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.transition import Transition
from clipflow.rendering.compositor import render_transition_frame
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.temporal import FrameHistory


def test_channel_isolation_and_uniform_edges():
    a = np.ones((25, 25, 4), np.float32)
    a[..., :3] = 0
    a[12, 12, :3] = 1
    op = EffectStack(effects=[dict(kind="chromatic_blur", red=0.1, green=0, blue=0)])
    result = render_stack(a, op, 0, frame_count=1)
    assert 0 < result[12, 12, 0] < 1
    np.testing.assert_array_equal(result[..., 1:], a[..., 1:])
    a[:] = 0.5
    edge = EffectStack(effects=[dict(kind="edge_glow")])
    np.testing.assert_array_equal(render_stack(a, edge, 0, frame_count=1), a)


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


def test_motion_blur_moving_patch():
    p = EffectProgram(frames=3, steps=[dict(id="motion", kind="pixel_motion_blur")])
    a = np.ones((64, 112, 4), np.float32)
    a[..., :3] = 0
    a[16:48, 20:52, :3] = np.random.default_rng(75).random((32, 32, 3))
    b = np.roll(a, 4, axis=1)
    with closing(FrameHistory(p)) as state:
        assert render_program(a, p, 0, history=state) is a
        out = render_program(b, p, 1, history=state)
        assert np.abs(out[20:44, 30:50] - b[20:44, 30:50]).mean() > 0.005
        np.testing.assert_array_equal(out[:, 85:], b[:, 85:])
        np.testing.assert_array_equal(render_program(b, p, 2, history=state), b)
