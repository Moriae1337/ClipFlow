import pytest
from pydantic import ValidationError

from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey
from clipflow.contracts.transform import Transform2D


def ramp(start, end):
    return ScalarCurve(keys=(ScalarKey(at=0, value=start), ScalarKey(at=1, value=end)))


def test_identity_and_off_canvas_points():
    sample = Transform2D().sample(0, width=641, height=361)
    assert (sample.anchor_x_px, sample.anchor_y_px) == (320.5, 180.5)
    assert sample.map_point(-4, 400) == (-4, 400)


@pytest.mark.parametrize("width,height", [(640, 360), (1920, 1080), (1080, 1920)])
def test_translation_follows_rotation_in_square_pixels(width, height):
    transform = Transform2D(
        anchor_x=0.25, anchor_y=0.6, offset_x=0.1, offset_y=-0.05, scale=1.5, rotation_deg=90
    )
    sample = transform.sample(0.5, width=width, height=height)
    x, y = width * 0.25, height * 0.6
    assert sample.map_point(x, y) == pytest.approx((0.35 * width, 0.55 * height))
    assert sample.map_point(x + 40, y) == pytest.approx((0.35 * width, 0.55 * height + 60))


def test_animated_parameters_round_trip_and_preserve_full_turns():
    handle = ScalarHandle(value=1)
    zoom = ScalarCurve(
        keys=(ScalarKey(at=0, value=1, outgoing=handle), ScalarKey(at=1, value=2, incoming=handle))
    )
    transform = Transform2D(
        anchor_x=ramp(0, 1),
        anchor_y=ramp(1, 0),
        offset_x=ramp(-1, 0),
        offset_y=ramp(0, 0.5),
        scale=zoom,
        rotation_deg=ramp(0, 720),
    )
    restored = Transform2D.model_validate_json(transform.model_dump_json())
    assert restored == transform
    sample = restored.sample(0.5, width=640, height=360)
    assert (sample.anchor_x_px, sample.anchor_y_px) == (320, 180)
    assert (sample.offset_x_px, sample.offset_y_px) == (-320, 90)
    assert sample.scale == pytest.approx(1.125)
    assert sample.rotation_deg == 360
    assert sample.map_point(360, 180) == pytest.approx((45, 270))


@pytest.mark.parametrize("bad", [0, -1, ramp(1, 0), False, "1.5", float("inf"), float("nan")])
def test_rejects_invalid_scale_at_construction(bad):
    with pytest.raises(ValidationError):
        Transform2D(scale=bad)


def test_rejects_scale_crossing_zero_between_valid_keys():
    handle = ScalarHandle(value=-1)
    scale = ScalarCurve(
        keys=(ScalarKey(at=0, value=1, outgoing=handle), ScalarKey(at=1, value=1, incoming=handle))
    )
    transform = Transform2D(scale=scale)
    with pytest.raises(ValueError, match="Sampled scale"):
        transform.sample(0.5, width=640, height=360)


@pytest.mark.parametrize("progress", [False, float("nan"), float("inf"), -0.5, 1.1])
def test_static_transform_checks_progress(progress):
    with pytest.raises(ValueError, match="Progress"):
        Transform2D().sample(progress, width=640, height=360)


@pytest.mark.parametrize("width,height", [(0, 1), (1, -1), (True, 1), (1, 0.5)])
def test_invalid_canvas(width, height):
    with pytest.raises(ValueError, match="Canvas"):
        Transform2D().sample(1, width=width, height=height)


def test_rejects_nonfinite_pixel_offset():
    with pytest.raises(ValueError, match="finite"):
        Transform2D(offset_x=1e308).sample(1, width=640, height=360)


def test_rejects_unknown_parameter():
    with pytest.raises(ValidationError):
        Transform2D.model_validate({"rotation": 90})
