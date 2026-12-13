"""Verify coverage arithmetic on binary and soft pixels."""

import numpy as np
import pytest

from clipflow.segmentation.combine import combine_masks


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
