"""Check the small pixel helpers: keys, masks, blur and palettes."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from clipflow.core.contracts.effects.blur import Blur, BlurSample
from clipflow.core.contracts.mask import Mask
from clipflow.core.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey
from clipflow.source.color import measure_chroma, measure_luma, measure_palette, measure_rgb


@pytest.mark.parametrize("depth,low,high", [(8, 16, 235)])
def test_nominal_range(depth, low, high):
    y = np.array([[low - 1, low, high, high + 1]], dtype=np.uint16)
    result = measure_luma(y, bit_depth=depth, color_range="tv")
    assert result["below_pct"] == result["above_pct"] == 25
    levels = result["nominal_pct"]
    assert levels["min"] < 0 and levels["max"] > 100
    assert levels["mean"] == levels["p50"] == 50
    assert levels["p01"] < 0 and levels["p99"] > 100
    endpoints = measure_luma(y[:, 1:3], bit_depth=depth, color_range="tv")["nominal_pct"]
    assert (endpoints["min"], endpoints["max"]) == (0, 100)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("measure", [measure_rgb, measure_palette])
def test_reject_rgb_codes_outside_declared_depth(measure):
    rgb = np.array([[[0, 1023, 1024]]], dtype=np.uint16)
    with pytest.raises(ValueError, match="declared depth"):
        measure(rgb, bit_depth=10)


def test_mismatched_planes():
    u = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        measure_chroma(u, u[:1], bit_depth=8)


@pytest.mark.parametrize("shape", ["ellipse"])
def test_zero_area_rotation_and_inversion(shape):
    m = Mask(shape=shape, width=0, invert=True, feather=1).sample(0.1, width=100, height=100)
    assert m.coverage(50, 50) == 1
    rotated = Mask(shape=shape, width=0.8, height=0.1, angle_deg=90).sample(1, width=100, height=100)
    assert rotated.coverage(50, 80) == 1
    assert rotated.coverage(80, 50) == 0


@pytest.mark.parametrize("angle", [-90, 0, 45, 90, 180, 270, 450])
def test_raster_and_point_masks_agree_on_hard_edges(angle):
    from clipflow.picture.rendering.raster.stack_cpu import mask_coverage

    mask = Mask(shape="rectangle", width=0.5, height=0.25, angle_deg=angle).sample(0, width=6, height=4)
    expected = [[mask.coverage(x + 0.5, y + 0.5) for x in range(6)] for y in range(4)]
    np.testing.assert_array_equal(mask_coverage(mask, 6, 4), expected)


def test_rectangle_corner_and_pixel_center():
    masks = [Mask(shape=s).sample(1, width=100, height=100) for s in ("ellipse", "rectangle")]
    assert [m.coverage(0.5, 0.5) for m in masks] == [0, 1]
    with pytest.raises(ValueError):
        masks[0].coverage(float("nan"), 0)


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


def test_curves():
    curve = ScalarCurve(
        keys=(ScalarKey(at=0, value=0, outgoing=ScalarHandle(value=-1)), ScalarKey(at=1, value=0.1))
    )
    blur = Blur(sigma=curve, perpendicular_ratio=0)
    assert blur.sample(1, width=10, height=20) == BlurSample(1, 0, 0)
    with pytest.raises(ValueError, match="sigma"):
        blur.sample(0.5, width=10, height=20)
    with pytest.raises(ValueError, match="finite"):
        Blur(sigma=1e308).sample(0, width=20, height=20)


@pytest.mark.parametrize("depth,dtype", [(10, np.uint16)])
def test_shares_and_depth(depth, dtype):
    peak = (1 << depth) - 1
    rgb = np.array([[[0, 0, peak], [peak, 0, 0], [peak, 0, 0], [peak, 0, 0]]], dtype=dtype)
    assert measure_palette(rgb, bit_depth=depth) == [
        {"hex": "#FF0000", "share_pct": 75.0}, {"hex": "#0000FF", "share_pct": 25.0},
    ]
