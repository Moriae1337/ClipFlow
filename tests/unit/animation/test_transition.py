"""Verify timeline, handles and boundary behavior at a cut."""

import pytest
from pydantic import ValidationError

from clipflow.application.editing.transition_fit import shorten_transition
from clipflow.contracts.plan import EditPlan
from clipflow.contracts.transition import Transition, validate_windows


def make(**kwargs):
    return Transition(**{"after_clip": 0, "duration_frames": 5, **kwargs})


def place(step, **kwargs):
    return step.window(**{"left_start": 0, "left_end": 10, "right_start": 10, "right_end": 20, **kwargs})


@pytest.mark.parametrize("alignment,start,end", [("start", 10, 15), ("center", 8, 13), ("end", 5, 10)])
def test_no_handles_on_cut(alignment, start, end):
    window = place(make(alignment=alignment))
    assert (window.start, window.end) == (start, end)
    assert window.required_head == window.required_tail == 0
    for i in range(start, end):
        assert window.sources(i) == ((i, None) if i < 10 else (None, i))
    for i in (start - 1, end, True, 10.0):
        with pytest.raises(ValueError):
            window.sources(i)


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


def test_explicit_hold_only_missing_handle_frames():
    w = place(make(mode="over", shortage="hold"), left_tail=1, right_head=1)
    assert (w.held_tail, w.held_head) == (2, 1)
    assert [w.sources(i) for i in range(8, 13)] == [(8, 9), (9, 9), (10, 10), (10, 11), (10, 12)]
    w = place(make(mode="over", shortage="hold", duration_frames=1))
    assert w.sources(10) == (9, 10)


@pytest.mark.parametrize(
    "args",
    [
        {"beat_frame": 0},
        {"beat_frame": 15},
        {"left_start": 9},
        {"right_end": 12},
        {"left_start": -1},
        {"right_end": 10},
        {"right_start": 9},
        {"right_start": 11},
        {"right_head": -1},
        {"left_tail": 1.2},
        {"beat_frame": False},
    ],
)
def test_bad_placement(args):
    with pytest.raises(ValueError):
        place(make(), **args)


@pytest.mark.parametrize(
    "args",
    [
        {"after_clip": -1},
        {"duration_frames": 0},
        {"duration_frames": True},
        {"mode": "fade"},
        {"shortage": "auto"},
        {"alignment": "other"},
    ],
)
def test_invalid_contract(args):
    with pytest.raises(ValidationError):
        make(**args)


def test_touching_is_allowed_but_overlap_fails():
    a = place(make(alignment="end"))
    b = place(make(alignment="start"))
    validate_windows([b, a])
    with pytest.raises(ValueError, match="overlap"):
        validate_windows([a, place(make())])


def test_nested_stack_json():
    step = make(incoming={"effects": [{"kind": "mask", "shape": "linear"}, {"kind": "blur", "sigma": 0.05}]})
    assert Transition.model_validate_json(step.model_dump_json()) == step


def _plan(**options):
    return EditPlan(
        music_path="silence.wav",
        music_end=2,
        transition_fps=30,
        clips=[
            dict(
                asset_path="input.mp4", source_start=i, source_end=i + 1, timeline_start=i, timeline_end=i + 1
            )
            for i in (0, 1)
        ],
        transitions=[dict(after_clip=0, duration_frames=12, **options)],
    )


def test_shortened_shake_preserves_peak_and_shutter_edges():
    amplitude = dict(keys=[dict(at=t, value=v) for t, v in [(0, 0), (0.5, 0.1), (1, 0)]])
    original = _plan(
        post=dict(
            effects=[dict(kind="camera_shake", amplitude=amplitude)],
            motion_blur=dict(samples=4),
        )
    )
    snapshot = original.model_dump_json()
    out = shorten_transition(original, 0, 6)
    post = out.transitions[0].post
    curve = post.effects[0].amplitude
    assert curve.value_at(3 / 6) == 0.1
    for f in (0, 5):
        assert all(curve.value_at(t / 6) == 0 for t in post.motion_blur.sample_frames(f, frame_count=6))
    assert EditPlan.model_validate_json(out.model_dump_json()) == out
    assert original.model_dump_json() == snapshot


def test_shortened_reverse_sweep_and_cut_fallback():
    original = _plan(
        mode="over",
        left_tail=6,
        right_head=6,
        wipe=dict(kind="linear_wipe", feather=0.2, reverse=True),
        post=dict(effects=[dict(kind="light_sweep")]),
    )
    fitted = shorten_transition(original, 0, 5, follow_wipe=True)
    sweep = fitted.transitions[0].post.effects[0]
    assert sweep.position.value_at(1 / 5) == pytest.approx(0.8)
    single = shorten_transition(original, 0, 1)
    assert single.transitions[0].post is None
    assert single.transition_windows()[0].sources(30) == (None, 30)
    with pytest.raises(ValueError, match="touch the cut"):
        shorten_transition(_plan(beat_time=1.1), 0, 3)
