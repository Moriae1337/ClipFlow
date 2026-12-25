"""Check mask cleanup, combination, edges and keys."""

import numpy as np
import pytest

from clipflow.picture.segmentation.mask_registry import combine_masks
from clipflow.picture.segmentation.mask_tools import (
    MaskEdges,
    MatteCleanup,
    clean_matte,
    key_mask,
    refine_edges,
)


@pytest.mark.parametrize("holes", [False])
def test_inclusive_area_diagonal_neighbors_and_border_protection(holes):
    mask = np.full((9, 12), 37, np.uint8)
    mask[2, 2:4] = 128
    mask[4, 5] = mask[5, 6] = mask[6, 7] = 224
    mask[0, 4] = mask[-1, 4] = mask[4, 0] = mask[4, -1] = 255
    expected = mask.copy()
    expected[2, 2:4] = 0
    if holes:
        mask, expected = 255 - mask, 255 - expected
    settings = MatteCleanup(fill_holes_px=2) if holes else MatteCleanup(remove_speckles_px=2)
    np.testing.assert_array_equal(clean_matte(mask, settings), expected)


def test_invalid_levels_limits_and_mask():
    for opts in (
        {"clip_black": 0.8, "clip_white": 0.8},
        {"clip_white": float("nan")},
        {"remove_speckles_px": -1},
        {"fill_holes_px": True},
    ):
        with pytest.raises(ValueError):
            MatteCleanup(**opts)
    with pytest.raises(ValueError, match="uint8"):
        clean_matte(np.zeros((1, 1, 3), np.uint8), MatteCleanup())


def test_soft_mask_operations_preserve_inputs():
    a = np.array([[255, 0, 128, 200]], np.uint8)
    b = np.array([[0, 255, 128, 100]], np.uint8)
    a.setflags(write=False)
    b.setflags(write=False)
    for operation, expected in {
        "union": [255, 255, 128, 200],
        "subtract": [255, 0, 0, 100],
        "intersect": [0, 0, 128, 100],
        "multiply": [0, 0, 64, 78],
        "invert": [0, 255, 127, 55],
    }.items():
        result = combine_masks(a, None if operation == "invert" else b, operation=operation)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, [expected])


def test_reject_ambiguous_inputs_before_arithmetic():
    a = np.ones((2, 3), np.uint8)
    for operation, b in (
        ("invert", a),
        ("multiply", None),
        ("unknown", a),
        ("union", a[:1]),
        ("subtract", a.astype(float)),
    ):
        with pytest.raises(ValueError):
            combine_masks(a, b, operation=operation)
    with pytest.raises(ValueError):
        combine_masks(a[..., None], operation="invert")


def test_defaults_are_independent_and_keep_partial_alpha():
    mask = np.array([[0, 64, 128, 255]], np.uint8)
    mask.setflags(write=False)
    result = refine_edges(mask, MaskEdges())
    np.testing.assert_array_equal(result, mask)
    assert not np.shares_memory(mask, result)


def test_median_precedes_expansion_and_feather_is_last():
    mask = np.zeros((21, 21), np.uint8)
    mask[7:14, 7:14] = 255
    mask[10, 10] = 0
    mask[2, 2] = 255
    result = refine_edges(mask, MaskEdges(smooth_px=1, expansion_px=1, feather_px=0.5))
    assert result[2, 2] == 0 and result[10, 10] == 255
    assert 0 < result[5, 10] < result[6, 10] < 255
    assert result.dtype == np.uint8 and result.shape == mask.shape
    assert mask[2, 2] == 255 and mask[10, 10] == 0


def test_reject_invalid_masks_and_parameters():
    for mask in (np.empty((0, 2), np.uint8), np.ones((2, 2)), np.ones((2, 2, 3), np.uint8)):
        with pytest.raises(ValueError, match="uint8"):
            refine_edges(mask, MaskEdges())
    for options in ({"smooth_px": -1}, {"expansion_px": True}, {"feather_px": float("nan")}):
        with pytest.raises(ValueError):
            MaskEdges(**options)


def test_ramps_inversion_and_straight_alpha():
    frame = np.array([[[0, 0, 0, 255], [128, 128, 128, 51], [255, 255, 255, 0]]], np.uint8)
    original = frame.copy()
    np.testing.assert_array_equal(key_mask(frame, kind="alpha"), [[255, 51, 0]])
    np.testing.assert_array_equal(key_mask(frame, kind="alpha", invert=True), [[0, 204, 255]])
    for kind, expected in [("luma", [0, 128, 255]), ("color", [255, 127, 0])]:
        settings = dict(kind=kind, color=(0, 0, 0), low=0, high=1)
        np.testing.assert_array_equal(key_mask(frame, **settings), [expected])
        np.testing.assert_array_equal(key_mask(frame, invert=True, **settings), 255 - np.array([expected]))
    np.testing.assert_array_equal(frame, original)


def test_chroma_ignores_neutral_offset_and_color_selects_near_pixels():
    rgb = np.array([[[0, 160, 0], [80, 240, 80], [255, 0, 0]]], np.uint8)
    settings = dict(color=(0, 160, 0), low=0.05, high=0.2)
    np.testing.assert_array_equal(key_mask(rgb, kind="chroma", **settings), [[0, 0, 255]])
    np.testing.assert_array_equal(key_mask(rgb, kind="color", **settings), [[255, 0, 0]])
    np.testing.assert_array_equal(key_mask(rgb, kind="chroma", invert=True, **settings), [[255, 255, 0]])


def test_reject_undefined_key_settings():
    rgb = np.zeros((1, 2, 3), np.uint8)
    for kwargs in [
        dict(kind="alpha"),
        dict(kind="luma", low=0.3, high=0.3),
        dict(kind="chroma", color=(0, -1, 0)),
        dict(kind="other"),
    ]:
        with pytest.raises(ValueError):
            key_mask(rgb, **kwargs)
    with pytest.raises(ValueError):
        key_mask(rgb.astype(float), kind="luma")
