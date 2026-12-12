import pytest

from clipflow.application.editing.retiming import (
    protect_dialogue_speeds,
    resolve_speeds,
)


def test_missing_speeds_use_normal_playback():
    assert resolve_speeds(None, 3) == [1.0, 1.0, 1.0]


def test_optional_per_shot_speeds():
    assert resolve_speeds(
        [None, 0.5, None], 3
    ) == [1.0, 0.5, 1.0]


def test_explicit_per_shot_speeds():
    assert resolve_speeds(
        [1.5, 0.25, 2], 3
    ) == [1.5, 0.25, 2.0]


def test_speed_count_must_match_shots():
    with pytest.raises(ValueError, match="one multiplier"):
        resolve_speeds([0.5], 3)


@pytest.mark.parametrize(
    "speed",
    [0, -1, True, False, float("nan"), float("inf"), "0.5"],
)
def test_invalid_playback_speed(speed):
    with pytest.raises(ValueError, match="shot 1"):
        resolve_speeds([1.0, speed, 1.0], 3)


def dialogue(index, start, end):
    return {
        "line": 0,
        "at_clip": index,
        "source_start": start,
        "source_end": end,
    }


@pytest.mark.parametrize("speed", [0.25, 0.5, 1.5, 2.0])
def test_own_dialogue_restores_normal_speed(speed):
    resolved, locked = protect_dialogue_speeds(
        [speed],
        [(100, 104)],
        [dialogue(0, 101, 103)],
    )

    assert resolved == [1.0]
    assert locked == [0]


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


def test_only_dialogue_clip_is_changed():
    speeds = [1.5, 0.5, 0.25]

    resolved, locked = protect_dialogue_speeds(
        speeds,
        [(0, 2), (10, 14), (20, 22)],
        [dialogue(1, 11, 13)],
    )

    assert resolved == [1.5, 1.0, 0.25]
    assert locked == [1]
    assert speeds == [1.5, 0.5, 0.25]


def test_multiple_lines_lock_each_clip_once():
    resolved, locked = protect_dialogue_speeds(
        [0.5],
        [(10, 16)],
        [dialogue(0, 10, 12), dialogue(0, 13, 15)],
    )

    assert resolved == [1.0]
    assert locked == [0]


def test_normal_speed_needs_no_correction():
    assert protect_dialogue_speeds(
        [1.0],
        [(10, 12)],
        [dialogue(0, 10, 12)],
    ) == ([1.0], [])


def test_unknown_dialogue_clip_is_rejected():
    with pytest.raises(ValueError, match="unknown clip"):
        protect_dialogue_speeds(
            [0.5],
            [(10, 12)],
            [dialogue(3, 10, 12)],
        )


def test_source_range_count_must_match_speeds():
    with pytest.raises(ValueError, match="one speed"):
        protect_dialogue_speeds([0.5], [], [])
