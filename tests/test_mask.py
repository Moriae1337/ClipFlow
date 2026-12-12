"""Check geometric coverage independently of image processing."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.mask import Mask
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey


@pytest.mark.parametrize("shape", ["ellipse", "rectangle", "linear"])
@pytest.mark.parametrize("invert", [True, False])
def test_feather(shape, invert):
    m = Mask(shape=shape, width=0.5, feather=0.1, invert=invert).sample(0, width=200, height=100)
    edge = 100 if shape == "linear" else 150
    assert [m.coverage(edge + i, 50) for i in (-5, 0, 5)] == [float(not invert), 0.5, float(invert)]


@pytest.mark.parametrize("shape", ["ellipse", "rectangle"])
def test_zero_area_rotation_and_inversion(shape):
    m = Mask(shape=shape, width=0, invert=True, feather=1).sample(0.1, width=100, height=100)
    assert m.coverage(50, 50) == 1
    rotated = Mask(shape=shape, width=0.8, height=0.1, angle_deg=90).sample(1, width=100, height=100)
    assert rotated.coverage(50, 80) == 1
    assert rotated.coverage(80, 50) == 0


@pytest.mark.parametrize("angle", [90, -90, 270, 450])
def test_hard_edge_quarter_turn(angle):
    mask = Mask(shape="linear", angle_deg=angle).sample(0, width=101, height=101)
    assert [mask.coverage(x, 50.5) for x in (20.5, 50.5, 80.5)] == [1, 1, 1]
    assert mask.coverage(50.5, 49.5) != mask.coverage(50.5, 51.5)


def test_rectangle_corner_and_pixel_center():
    masks = [Mask(shape=s).sample(1, width=100, height=100) for s in ("ellipse", "rectangle")]
    assert [m.coverage(0.5, 0.5) for m in masks] == [0, 1]
    with pytest.raises(ValueError):
        masks[0].coverage(float("nan"), 0)


@pytest.mark.parametrize(
    "args",
    [
        {"shape": "other"},
        {"width": -1},
        {"height": "1"},
        {"feather": -1},
        {"center_x": float("nan")},
        {"invert": 1},
    ],
)
def test_reject_bad_mask(args):
    with pytest.raises(ValidationError):
        Mask(**{"shape": "ellipse", **args})


def test_animated_off_canvas_and_bad_feather():
    sweep = ScalarCurve(keys=(ScalarKey(at=0, value=-1), ScalarKey(at=1, value=2)))
    m = Mask(shape="linear", center_x=sweep)
    assert [m.sample(t, width=100, height=80).coverage(10, 20) for t in (0, 0.5, 1)] == [0, 1, 1]
    with pytest.raises(ValidationError):
        Mask(shape="rectangle", width=sweep)
    curve = ScalarCurve(
        keys=(ScalarKey(at=0, value=0, outgoing=ScalarHandle(value=-1)), ScalarKey(at=1, value=0))
    )
    with pytest.raises(ValueError):
        Mask(shape="ellipse", feather=curve).sample(0.5, width=10, height=10)
