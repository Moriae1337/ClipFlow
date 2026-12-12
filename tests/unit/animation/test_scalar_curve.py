import pytest
from pydantic import ValidationError

from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey


@pytest.mark.parametrize("segments", [1, 7, 128, 1023])
def test_dense_mixed_curve_boundaries(segments):
    curve = ScalarCurve(keys=tuple(
        ScalarKey(at=i / segments, value=i, hold=i < segments and i % 2 == 0)
        for i in range(segments + 1)
    ))
    for i in range(segments):
        assert curve.value_at(i / segments) == i
        assert curve.value_at((i + .5) / segments) == pytest.approx(i + (.5 if i % 2 else 0))
    assert curve.value_at(1) == segments


@pytest.mark.parametrize("duration", [12, 24])
@pytest.mark.parametrize("cubic", [False, True])
def test_zoom_round_trip(duration, cubic):
    handle = ScalarHandle(value=1) if cubic else None
    curve = ScalarCurve(
        keys=(
            ScalarKey(at=0, value=1, outgoing=handle),
            ScalarKey(at=0.5, value=1.46, incoming=handle, outgoing=handle),
            ScalarKey(at=1, value=1, incoming=handle),
        )
    )
    restored = ScalarCurve.model_validate_json(curve.model_dump_json())
    assert restored == curve
    for key in curve.keys:
        assert restored.value_at(key.at) == key.value
    for i in range(duration + 1):
        t = i / duration
        expected = 1 + 0.46 * (1 - abs(2 * t - 1)) ** (3 if cubic else 1)
        assert abs(restored.value_at(t) - expected) <= 1e-12


def test_asymmetric_time_handles_allow_an_excursion_between_equal_values():
    curve = ScalarCurve(
        keys=(
            ScalarKey(at=0, value=-1, outgoing=ScalarHandle(value=3, influence=25)),
            ScalarKey(at=1, value=-1, incoming=ScalarHandle(value=3, influence=75)),
        )
    )
    # The horizontal controls are both 0.25, so u=0.5 occurs at progress 0.3125.
    assert abs(curve.value_at(0.3125) - 2) <= 1e-12


def test_split_handles_and_missing_neighbors_use_segment_local_progress():
    curve = ScalarCurve(
        keys=(
            ScalarKey(at=0, value=0),
            ScalarKey(at=0.25, value=3, incoming=ScalarHandle(value=2), outgoing=ScalarHandle(value=-1)),
            ScalarKey(at=1, value=0),
        )
    )
    assert curve.value_at(0.125) == pytest.approx(1.5)
    assert curve.value_at(0.625) == pytest.approx(0.375)


@pytest.mark.parametrize("positions", [(), (0,), (0.1, 1), (0, 0.9), (0, 0, 1), (0, 0.6, 0.3, 1)])
def test_rejects_invalid_key_positions(positions):
    with pytest.raises(ValidationError):
        ScalarCurve(keys=tuple(ScalarKey(at=t, value=0) for t in positions))


@pytest.mark.parametrize("index,side", [(0, "incoming"), (1, "outgoing")])
def test_rejects_unused_handles(index, side):
    keys = [{"at": 0, "value": 0}, {"at": 1, "value": 1}]
    keys[index][side] = {"value": 1}
    with pytest.raises(ValidationError):
        ScalarCurve.model_validate({"keys": keys})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.5"])
def test_rejects_invalid_numbers(bad):
    with pytest.raises(ValidationError):
        ScalarKey(at=0, value=bad)
    with pytest.raises(ValidationError):
        ScalarKey(at=bad, value=1)
    with pytest.raises(ValidationError):
        ScalarHandle(value=bad)


@pytest.mark.parametrize("bad", [-0.01, 101, float("nan"), False])
def test_rejects_invalid_influence(bad):
    with pytest.raises(ValidationError):
        ScalarHandle(value=0, influence=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), False])
def test_rejects_invalid_progress(bad):
    curve = ScalarCurve(keys=(ScalarKey(at=0, value=0), ScalarKey(at=1, value=1)))
    with pytest.raises(ValueError):
        curve.value_at(bad)
