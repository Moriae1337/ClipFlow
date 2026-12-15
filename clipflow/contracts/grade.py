"""Validate normalized RGB curves shared by preview and composition grades."""


def validate_curves(curves: dict[str, list[list[float]]]) -> None:
    """Check piecewise-linear channels before sampling a grade."""
    for name, points in curves.items():
        if name not in ("master", "red", "green", "blue"):
            raise ValueError("Unknown curve channel")
        if not 2 <= len(points) <= 33 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Expected 2 to 33 normalized [input, output] pairs")
        if points[0][0] != 0 or points[-1][0] != 1 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            raise ValueError("Curve inputs must increase from 0 to 1")
