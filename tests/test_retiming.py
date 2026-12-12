import pytest

from clipflow.contracts.retiming import (
    available_playback_duration,
    playback_duration,
    preview_frame,
)


@pytest.mark.parametrize(
    ("song_time", "origin", "fps", "expected"),
    [
        (5.0, 5.0, 30, 0),
        (6.237, 5.0, 30, 37),
        (5.25, 5.0, 10, 2),
        (5.75, 5.0, 10, 8),
        (19.76308, 1.02, 30, 562),
        (19.76308, 1.02, 60, 1125),
    ],
)
def test_preview_frame_uses_song_origin_and_rounds_ties_to_even(song_time, origin, fps, expected):
    assert preview_frame(song_time, origin, fps) == expected


def test_default_playback_duration():
    assert playback_duration(2.0) == 2.0


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (0.25, 8.0),
        (0.5, 4.0),
        (1.0, 2.0),
        (1.5, 4 / 3),
        (2.0, 1.0),
    ],
)
def test_playback_duration(speed, expected):
    assert playback_duration(2.0, speed) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_playback_values(value):
    with pytest.raises(ValueError):
        playback_duration(2.0, value)

    with pytest.raises(ValueError):
        playback_duration(value)


@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (0.25, 116 / 30),
        (0.5, 58 / 30),
        (1.0, 29 / 30),
        (2.0, 14.5 / 30),
    ],
)
def test_available_playback_duration(speed, expected):
    assert available_playback_duration(
        100, 101, speed
    ) == pytest.approx(expected)


def test_available_duration_preserves_existing_calculation():
    assert available_playback_duration(
        10, 14
    ) == 14 - 10 - 1 / 30


def test_available_duration_respects_planning_fps():
    assert available_playback_duration(
        0, 1, speed=0.5, fps=60
    ) == pytest.approx(59 / 30)


def test_short_source_can_be_extended_by_slow_motion():
    assert available_playback_duration(0, 0.4) < 0.5
    assert available_playback_duration(0, 0.4, 0.5) > 0.5


def test_source_shorter_than_margin_has_no_capacity():
    assert available_playback_duration(0, 0.01) == 0.0


@pytest.mark.parametrize("fps", [0, -30])
def test_invalid_planning_fps(fps):
    with pytest.raises(ValueError, match="fps"):
        available_playback_duration(0, 1, fps=fps)


@pytest.mark.parametrize(
    "speed",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_available_playback_speed(speed):
    with pytest.raises(ValueError, match="speed"):
        available_playback_duration(0, 1, speed=speed)
