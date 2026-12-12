"""Check primary controls in isolation and with the existing grading stages."""
import numpy as np
import pytest

from clipflow.rendering.grade import PrimaryGrade, _cube, validate_grade


def test_exposure_doubles_linear_light():
    linear = np.array([[0.005, 0.1, 0.5]])
    rgb = np.where(linear < 0.018, linear * 4.5, 1.099 * linear ** 0.45 - 0.099)
    expected = np.array([[0.045, 1.099 * 0.2 ** 0.45 - 0.099, 1.0]])
    np.testing.assert_allclose(PrimaryGrade(exposure=1).apply(rgb), expected)


def test_contrast_pivot_and_clipping():
    rgb = np.array([[0.0, 0.5, 1.0], [0.25, 0.5, 0.75]])
    corrected = PrimaryGrade(contrast=1.5).apply(rgb)
    np.testing.assert_allclose(corrected, [[0, 0.5, 1], [0.125, 0.5, 0.875]])


def test_saturation_zero_and_gradient_order():
    primary = PrimaryGrade(saturation=0)
    validate_grade(None, 0.65, primary=primary)
    np.testing.assert_allclose(primary.apply(np.array([[1., 0., 0.]])), [[0.2126] * 3])
    cube = _cube(["#0000FF", "#FF0000"], 1, primary=primary)
    np.testing.assert_allclose(cube[0], [0, 0, 1])
    np.testing.assert_allclose(cube[-1], [1, 0, 0])


@pytest.mark.parametrize("args", [
    {"exposure": float("nan")}, {"exposure": 3.1}, {"exposure": -3.1},
    {"contrast": -0.1}, {"contrast": float("inf")}, {"saturation": 2.1}, {"saturation": -1},
])
def test_invalid_controls(args):
    with pytest.raises(ValueError):
        PrimaryGrade(**args)
