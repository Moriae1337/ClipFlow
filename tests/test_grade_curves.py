"""Check curve composition, independent channels and gradient compatibility."""
import numpy as np
import pytest

from clipflow.rendering.grade import _cube, validate_grade


def test_curve_order_and_standalone_mode():
    curves = {"master": [[0, 0], [0.5, 0.75], [1, 1]], "blue": [[0, 0], [1, 0.5]]}
    validate_grade(None, 0.65, curves)
    rgb = _cube(None, 0.65, curves)
    np.testing.assert_allclose(rgb[len(rgb) // 2], [0.75, 0.75, 0.375])
    np.testing.assert_allclose(rgb, _cube(["#112233", "#FFFFFF"], 0, curves))


def test_curve_after_gradient_blend():
    gradient = ["#000000", "#FFFFFF"]
    plain = _cube(gradient, 0.65)
    assert np.array_equal(plain, _cube(gradient, 0.65, {}))
    result = _cube(gradient, 0.65, {"red": [[0, 1], [1, 0]]})
    np.testing.assert_allclose(result[:, 0], 1 - plain[:, 0])
    np.testing.assert_array_equal(result[:, 1:], plain[:, 1:])


@pytest.mark.parametrize("curves", [
    None, {}, {"alpha": [[0, 0], [1, 1]]}, {"blue": [[0, 0], [0, 1], [1, 1]]},
    {"red": [[0.1, 0], [1, 1]]}, {"green": [[0, 1.2], [1, 1]]},
    {"master": [[0, float("nan")], [1, 1]]}, {"master": [[0], [1, 1]]},
])
def test_invalid_curves(curves):
    with pytest.raises(ValueError):
        validate_grade(None, 0.65, curves)
