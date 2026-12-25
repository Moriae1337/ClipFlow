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


@pytest.mark.parametrize(
    "value",
    [float("nan")],
)
def test_invalid_playback_values(value):
    with pytest.raises(ValueError):
        playback_duration(2.0, value)

    with pytest.raises(ValueError):
        playback_duration(value)


def test_source_shorter_than_margin_has_no_capacity():
    assert available_playback_duration(0, 0.01) == 0.0


def test_speed_count_must_match_shots():
    with pytest.raises(ValueError, match="one multiplier"):
        resolve_speeds([0.5], 3)


def dialogue(index, start, end):
    return {
        "line": 0,
        "at_clip": index,
        "source_start": start,
        "source_end": end,
    }


def test_voiceover_preserves_requested_speed():
    resolved, locked = protect_dialogue_speeds(
        [0.5],
        [(100, 104)],
        [dialogue(0, 250, 253)],
    )

    assert resolved == [0.5]
    assert locked == []


def test_trim_after_dialogue_allows_slow_motion():
    resolved, locked = protect_dialogue_speeds(
        [0.25],
        [(103, 106)],
        [dialogue(0, 100, 103)],
    )

    assert resolved == [0.25]
    assert locked == []


def test_multiple_lines_lock_each_clip_once():
    resolved, locked = protect_dialogue_speeds(
        [0.5],
        [(10, 16)],
        [dialogue(0, 10, 12), dialogue(0, 13, 15)],
    )

    assert resolved == [1.0]
    assert locked == [0]


@pytest.mark.parametrize("enabled, cut, repeated, expected, single", [(False, False, False, "native", False)])
def test_interpolation_priority(single, enabled, cut, repeated, expected):
    frame = FrameSelection(120, 120, 0.0) if single else FrameSelection(120, 121, 0.45)
    decision = decide_interpolation(frame, enabled=enabled, scene_cut=cut, repeated=repeated)
    assert decision == InterpolationDecision("original" if single else expected, frame)


def test_cut_protects_gap_until_next_source_timestamp():
    stamps = (0.0, 0.04, 0.12)
    before = decide_interpolation(select_frame(stamps, 0.119), enabled=True, scene_cut=True)
    at_cut = decide_interpolation(select_frame(stamps, 0.12), enabled=True, scene_cut=True)
    assert before.action == "cut"
    assert before.frame.left == 1
    assert at_cut == InterpolationDecision("original", FrameSelection(2, 2, 0.0))
