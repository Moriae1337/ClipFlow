"""Check speed changes and their interpolation policy."""

import pytest

from clipflow.core.contracts.retiming import (
    available_playback_duration,
    playback_duration,
)
from clipflow.core.contracts.time_map import FrameSelection
from clipflow.editing.cut.speed_policy import protect_dialogue_speeds, resolve_speeds
from clipflow.picture.rendering.enhance.interpolation import InterpolationDecision, decide_interpolation
from tests.helpers.evidence import select_frame


def test_invalid_playback_values():
    with pytest.raises(ValueError):
        playback_duration(2.0, float("nan"))
    with pytest.raises(ValueError):
        playback_duration(float("nan"))


def test_source_shorter_than_margin_has_no_capacity():
    assert available_playback_duration(0, 0.01) == 0.0


def test_speed_count_must_match_shots():
    with pytest.raises(ValueError, match="one multiplier"):
        resolve_speeds([0.5], 3)


def test_dialogue_locks_only_overlapping_clips_once_and_keeps_correction_order():
    lines = [dict(at_clip=i, source_start=10, source_end=13) for i in (0, 1, 2, 3, 1, 0)]
    rates, locked = protect_dialogue_speeds(
        [1.0, 0.5, 0.25, 0.5], [(10, 16), (10, 16), (13, 16), (100, 104)], lines, curves={0, 1})
    assert rates == [1.0, 1.0, 0.25, 0.5]
    assert locked == [1, 0]


def test_disabled_interpolation_keeps_native_frame_selection():
    frame = FrameSelection(120, 121, 0.45)
    assert decide_interpolation(frame, enabled=False, scene_cut=False) == InterpolationDecision("native", frame)


def test_cut_protects_gap_until_next_source_timestamp():
    stamps = (0.0, 0.04, 0.12)
    before = decide_interpolation(select_frame(stamps, 0.119), enabled=True, scene_cut=True)
    at_cut = decide_interpolation(select_frame(stamps, 0.12), enabled=True, scene_cut=True)
    assert before.action == "cut"
    assert before.frame.left == 1
    assert at_cut == InterpolationDecision("original", FrameSelection(2, 2, 0.0))
