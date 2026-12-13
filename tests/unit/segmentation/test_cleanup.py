"""Check alpha remapping and selective component cleanup."""

import numpy as np
import pytest

from clipflow.segmentation.cleanup import MatteCleanup, clean_matte


def test_levels_preserve_soft_values_and_leave_input_alone():
    mask = np.array([[0, 20, 70, 120, 170, 220, 255]], np.uint8)
    mask.setflags(write=False)
    result = clean_matte(mask, MatteCleanup())
    assert not np.shares_memory(mask, result)
    np.testing.assert_array_equal(result, mask)
    clipped = clean_matte(mask, MatteCleanup(clip_black=20 / 255, clip_white=220 / 255))
    np.testing.assert_array_equal(clipped, [[0, 0, 64, 128, 191, 255, 255]])


@pytest.mark.parametrize("holes", [False, True])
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
