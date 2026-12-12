import pytest

from clipflow.contracts.retiming import playback_duration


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
