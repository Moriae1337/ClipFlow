"""Animate two relative cubic handles per side of a fixed canvas."""

from dataclasses import dataclass
from typing import Literal, Tuple

from pydantic import BaseModel, ConfigDict, model_validator

from clipflow.contracts.corner_pin import PinPoint, Point
from clipflow.contracts.effect_sampling import check_canvas

Handles = Tuple[PinPoint, PinPoint]
Pair = Tuple[Point, Point]
_ZERO = PinPoint(x=0, y=0)


@dataclass(frozen=True)
class BezierWarpSample:
    """Store normalized handle offsets from straight edges at one and two thirds."""

    top: Pair
    bottom: Pair
    left: Pair
    right: Pair


def _bound(a: Pair, b: Pair, axis: int) -> float:
    """Bound both partial derivatives of a linearly blended pair of cubic offsets."""
    slopes = max(max(abs(p[axis]), abs(q[axis] - p[axis]), abs(q[axis])) for p, q in (a, b))
    gap = max(abs(p[axis] - q[axis]) for p, q in zip(a, b))
    return 3 * slopes + 0.75 * gap


class BezierWarpEffect(BaseModel):
    """Bend edges via normalized cubic handle offsets while keeping corners fixed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["bezier_warp"] = "bezier_warp"
    top: Handles = (_ZERO, _ZERO)
    bottom: Handles = (_ZERO, _ZERO)
    left: Handles = (_ZERO, _ZERO)
    right: Handles = (_ZERO, _ZERO)

    @model_validator(mode="after")
    def validate_endpoints(self) -> "BezierWarpEffect":
        self.sample(0, width=1, height=1)
        self.sample(1, width=1, height=1)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> BezierWarpSample:
        """Require a contraction for the inverse map at each sampled frame."""
        check_canvas(width, height)

        def pair(handles: Handles) -> Pair:
            return handles[0].sample(progress), handles[1].sample(progress)

        s = BezierWarpSample(pair(self.top), pair(self.bottom), pair(self.left), pair(self.right))
        for axis in (0, 1):
            if _bound(s.top, s.bottom, axis) + _bound(s.left, s.right, axis) > 0.85:
                raise ValueError("Bézier warp exceeds the safe slope bound. Reduce handle offsets.")
        return s
