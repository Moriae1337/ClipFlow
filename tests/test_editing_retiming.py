import pytest

from clipflow.application.editing.retiming import resolve_speeds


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
