"""Check normalized spatial blur separately from shutter sampling."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.blur import Blur, BlurSample
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarHandle, ScalarKey


@pytest.mark.parametrize("w,h", [(640, 360), (360, 640), (1080, 1920)])
def test_axis_units(w, h):
    size = min(w, h) * 0.05
    assert Blur(sigma=0.05, perpendicular_ratio=0.25, angle_deg=-15).sample(
        0.5, width=w, height=h
    ) == BlurSample(size, size / 4, -15)
    assert Blur().sample(1, width=w, height=h) == BlurSample(0, 0, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma": -1},
        {"sigma": True},
        {"sigma": float("inf")},
        {"angle_deg": float("nan")},
        {"perpendicular_ratio": 1.1},
        {"perpendicular_ratio": -0.1},
        {"typo": 0},
    ],
)
def test_invalid(kwargs):
    with pytest.raises(ValidationError):
        Blur(**kwargs)


@pytest.mark.parametrize(
    "p,w,h",
    [(True, 1, 1), (-0.1, 1, 1), (float("nan"), 1, 1), (1.01, 1, 1), (0, 1, 0), (0, True, 1), (0, 1.2, 1)],
)
def test_bad_grid(p, w, h):
    with pytest.raises(ValueError):
        Blur().sample(p, width=w, height=h)


def test_curves():
    curve = ScalarCurve(
        keys=(ScalarKey(at=0, value=0, outgoing=ScalarHandle(value=-1)), ScalarKey(at=1, value=0.1))
    )
    blur = Blur(sigma=curve, perpendicular_ratio=0)
    assert blur.sample(1, width=10, height=20) == BlurSample(1, 0, 0)
    with pytest.raises(ValueError, match="sigma"):
        blur.sample(0.5, width=10, height=20)
    with pytest.raises(ValueError, match="finite"):
        Blur(sigma=1e308).sample(0, width=20, height=20)
