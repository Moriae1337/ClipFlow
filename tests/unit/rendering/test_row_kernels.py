"""Compare compiled I420 unpacking with NumPy."""

import numpy as np
import pytest

from clipflow.picture.rendering.pixel import engine
from clipflow.picture.rendering.raster.rows import compiled_rows


def test_i420_odd_chroma_height(monkeypatch):
    if pytest.importorskip("numba").config.DISABLE_JIT:
        pytest.skip("Numba compilation is disabled")
    monkeypatch.setenv("CLIPFLOW_EFFECTS", "cpu")
    h, w = 258, 260
    raw = np.random.default_rng(9).integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
    assert compiled_rows(raw) is not None
    np.testing.assert_array_equal(engine._unpack_for_effects(raw, w, h), engine.unpack_i420(raw, w, h))
