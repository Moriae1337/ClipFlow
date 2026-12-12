"""Check source luma gating of a combined grade."""
import numpy as np
import pytest

from clipflow.rendering.grade import PrimaryGrade, _cube
from clipflow.rendering.luma import LumaMask
from clipflow.rendering.selective import SelectiveColor


def test_smooth_edges_and_bt709_weights():
    gray = np.linspace(0, 1, 9)[:, None] * np.ones(3)
    mask = LumaMask(low=0.25, high=0.75, feather=0.25)
    np.testing.assert_allclose(mask.weights(gray).ravel(), [0, 0.5, 1, 1, 1, 1, 1, 0.5, 0], atol=1e-12)
    shadows = LumaMask(low=0, high=0.24, feather=0.32)
    np.testing.assert_allclose(shadows.weights(np.eye(3)).ravel(), [1, 0, 1])


def test_gate_uses_original_rgb_after_all_adjustments():
    original = _cube(None, 0)
    args = (["#030510", "#d3ebf2"], 0.78, {"red": [[0, 1], [1, 0]]},
            PrimaryGrade(exposure=1), [SelectiveColor(hue=0, restore=1, hue_shift=120)])
    global_grade = _cube(*args)
    mask = LumaMask(low=0, high=0.24, feather=0.32)
    result = _cube(*args, luma_mask=mask)
    np.testing.assert_allclose(result, original + mask.weights(original) * (global_grade - original))
    np.testing.assert_allclose(result[32], [0, 1, 0], atol=1e-5)
    np.testing.assert_array_equal(result[-1], original[-1])
    curves = {"red": [[0, 0], [1, 0]]}
    np.testing.assert_array_equal(_cube(None, 0, curves, luma_mask=mask)[-1], original[-1])


@pytest.mark.parametrize("bad", [
    {"low": -1}, {"low": 0.9}, {"high": 2}, {"feather": 0}, {"feather": float("nan")}, {"typo": 0},
])
def test_bad_mask(bad):
    with pytest.raises(ValueError):
        LumaMask.model_validate({"low": 0, "high": 0.24, "feather": 0.32, **bad})
