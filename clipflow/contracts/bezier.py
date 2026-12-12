"""Cubic Bézier coordinates for timing and animated parameters."""


def cubic_bezier(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    """Evaluate a cubic Bézier coordinate."""
    v = 1.0 - u
    return v**3 * p0 + 3 * v**2 * u * p1 + 3 * v * u**2 * p2 + u**3 * p3


def normalized_derivative(a: float, b: float, u: float) -> float:
    """Evaluate the derivative for control coordinates (0, a, 1 - b, 1)."""
    v = 1.0 - u
    return 3 * (a * v**2 + 2 * (1 - a - b) * v * u + b * u**2)


def solve_normalized(a: float, b: float, position: float) -> float:
    """Find u for an increasing cubic with controls (0, a, 1 - b, 1).

    :param position: Normalized coordinate in [0, 1].
    :returns: Approximate parameter. Callers handle exact endpoint values.
    """
    lo, hi = 0.0, 1.0
    for _ in range(53):
        u = (lo + hi) / 2
        value = cubic_bezier(0, a, 1 - b, 1, u)
        if value == position:
            return u
        if value < position:
            lo = u
        else:
            hi = u
    return u
