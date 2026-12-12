import pytest
from pydantic import ValidationError

from clipflow.contracts.layer_effects import MotionBlur, Opacity
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey


def fade(start=0, end=1):
    return ScalarCurve(
        keys=(
            ScalarKey(at=0, value=start, outgoing=ScalarHandle(value=start)),
            ScalarKey(at=1, value=end, incoming=ScalarHandle(value=end)),
        )
    )


def test_constant_and_animated_opacity():
    assert Opacity().sample(0.5) == 1
    assert Opacity(value=0.5).sample(1) * 0.5 == 0.25
    assert Opacity(value=0).sample(0) == 0
    item = Opacity(value=fade())
    loaded = Opacity.model_validate_json(item.model_dump_json())
    assert loaded == item
    assert [loaded.sample(i / 4) for i in range(5)] == pytest.approx([0, 0.15625, 0.5, 0.84375, 1])
    assert Opacity(value=fade(1, 0)).sample(0.25) == pytest.approx(0.84375)


@pytest.mark.parametrize("bad", [-0.1, 1.1, True, "0.5", float("nan"), float("inf"), fade(0, 1.1)])
def test_invalid_opacity(bad):
    with pytest.raises(ValidationError):
        Opacity(value=bad)


@pytest.mark.parametrize("bad", [-1, 2, True, float("nan")])
def test_constant_opacity_checks_progress(bad):
    with pytest.raises(ValueError, match="Progress"):
        Opacity().sample(bad)


@pytest.mark.parametrize("control", [-1, 2])
def test_invalid_sample_between_valid_keys(control):
    h = ScalarHandle(value=control)
    curve = ScalarCurve(keys=(ScalarKey(at=0, value=0, outgoing=h), ScalarKey(at=1, value=1, incoming=h)))
    with pytest.raises(ValueError, match="Sampled opacity"):
        Opacity(value=curve).sample(0.5)


def test_fast_zoom_samples_match_reference_on_both_sides_of_cut():
    blur = MotionBlur(samples=7, shutter_degrees=315)
    assert MotionBlur.model_validate_json(blur.model_dump_json()) == blur
    assert blur.sample_frames(0, frame_count=4) == tuple(i / 8 for i in range(7))
    for frame in (1, 2, 3):
        assert blur.sample_frames(frame, frame_count=4) == tuple(frame + (i - 3) / 8 for i in range(7))


def test_even_shutter_and_disabled_motion():
    assert MotionBlur(samples=2).sample_frames(1, frame_count=2) == (0.875, 1.125)
    assert MotionBlur().sample_frames(1, frame_count=2) == (1.0,)
    assert MotionBlur(samples=7, shutter_degrees=0).sample_frames(1, frame_count=2) == (1.0,)


@pytest.mark.parametrize("count", [1, 2, 8])
def test_full_shutter_stays_in_segment(count):
    for n in range(1, 17):
        blur = MotionBlur(samples=n, shutter_degrees=360)
        for frame in range(count):
            times = blur.sample_frames(frame, frame_count=count)
            assert len(times) == n and 0 <= times[0] <= times[-1] < count
            assert all(a < b for a, b in zip(times, times[1:]))


@pytest.mark.parametrize(
    "samples,angle", [(0, 180), (17, 180), (True, 180), (2, -1), (2, 361), (2, float("nan"))]
)
def test_invalid_shutter(samples, angle):
    with pytest.raises(ValidationError):
        MotionBlur(samples=samples, shutter_degrees=angle)


@pytest.mark.parametrize("frame,count", [(-1, 3), (0, 0), (2, 2), (True, 3), (0, False), (0.5, 3)])
def test_invalid_frame(frame, count):
    with pytest.raises(ValueError, match="Frame"):
        MotionBlur().sample_frames(frame, frame_count=count)
