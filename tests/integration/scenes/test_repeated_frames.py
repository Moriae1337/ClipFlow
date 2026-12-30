"""Verify repeated-frame detection for interpolation."""

import numpy as np
import pytest

from clipflow.picture.rendering.enhance.interpolation import looks_repeated


@pytest.mark.parametrize("x,y", [(317, 177)])
def test_tiny_motion_near_block_boundaries_is_preserved(x, y):
    a = np.zeros((180, 320, 3), dtype=np.uint8)
    b = a.copy()
    b[y : y + 3, x : x + 3, 1] = 16
    assert not looks_repeated(a, b)
