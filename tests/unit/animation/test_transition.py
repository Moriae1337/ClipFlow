"""Verify timeline, handles and boundary behavior at a cut."""

import pytest

from clipflow.core.contracts.effects.transition import Transition


def make(**kwargs):
    return Transition(**{"after_clip": 0, "duration_frames": 5, **kwargs})


def place(step, **kwargs):
    return step.window(**{"left_start": 0, "left_end": 10, "right_start": 10, "right_end": 20, **kwargs})


def test_progress_is_shared_by_both_layers():
    w = place(make(duration_frames=8))
    assert [w.progress(i) for i in (6, 10, 13)] == [0, 0.5, 0.875]
    with pytest.raises(ValueError):
        w.progress(14)
    assert place(make(duration_frames=1)).progress(10) == 0


def test_shift_anchor_without_moving_cut():
    step = make(mode="over")
    w = place(step, beat_frame=11, left_tail=4, right_head=1)
    assert (w.start, w.cut, w.end) == (9, 10, 14)
    assert (w.required_head, w.required_tail) == (1, 4)
    assert [w.sources(i) for i in range(9, 14)] == [(i, i) for i in range(9, 14)]
    with pytest.raises(ValueError, match="tail=1, incoming head=1"):
        place(step, beat_frame=11, left_tail=3)
