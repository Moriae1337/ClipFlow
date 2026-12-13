"""Check mask-space edge operations without inference or media files."""

import numpy as np
import pytest

from clipflow.segmentation.edges import MaskEdges, refine_edges


def test_defaults_are_independent_and_keep_partial_alpha():
    mask = np.array([[0, 64, 128, 255]], np.uint8)
    mask.setflags(write=False)
    result = refine_edges(mask, MaskEdges())
    np.testing.assert_array_equal(result, mask)
    assert not np.shares_memory(mask, result)


def test_signed_radius_grows_an_ellipse_and_shrinks_its_complement():
    point = np.zeros((5, 5), np.uint8)
    point[2, 2] = 128
    cross = point.copy()
    cross[1:4, 2] = cross[2, 1:4] = 128
    np.testing.assert_array_equal(refine_edges(point, MaskEdges(expansion_px=1)), cross)
    np.testing.assert_array_equal(refine_edges(255 - point, MaskEdges(expansion_px=-1)), 255 - cross)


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
