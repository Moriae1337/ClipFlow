"""Map named scalar controls to existing animated fields with bounded numeric operations."""

from math import isfinite, sin, tau
from typing import Annotated, Literal, Optional, Tuple, Union, get_args

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from clipflow.core.contracts.effects.effect_sampling import Animated, check_progress, noise_channels, resolve
from clipflow.core.contracts.effects.lights import LightEffect
from clipflow.core.contracts.effects.transform import Transform2D
from clipflow.core.contracts.scalar_curve import ScalarCurve

ControlName = Annotated[str, Field(min_length=1, max_length=80, pattern=r"\S")]


class NoiseToken(BaseModel):
    """Sample a signed Camera Shake channel at a position in knot intervals."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal["noise"]
    seed: int = Field(default=0, strict=True, ge=0, le=4294967295)
    channel: int = Field(default=0, strict=True, ge=0, le=2)


Token = Union[StrictFloat, NoiseToken, Literal["x", "t", "+", "-", "*", "min", "max", "sin_turns"]]
Interval = Tuple[float, float]


def _evaluate(tokens: Tuple[Token, ...], x: Interval, t: Interval) -> Interval:
    """Use point intervals for sampling and conservative ranges during validation."""
    stack: list[Interval] = []
    for token in tokens:
        if isinstance(token, float):
            result = (token, token)
        elif isinstance(token, NoiseToken):
            if not stack:
                raise ValueError("Noise requires a position.")
            a, b = stack.pop()
            result = (noise_channels(token.seed, a)[token.channel],) * 2 if a == b else (-1.0, 1.0)
        elif token in ("x", "t"):
            result = x if token == "x" else t
        elif token == "sin_turns" and stack:
            a, b = stack.pop()
            if not isfinite(tau * max(abs(a), abs(b))):
                raise ValueError("Invalid sine argument.")
            result = (sin(tau * a),) * 2 if a == b else (-1.0, 1.0)
        elif token != "sin_turns" and len(stack) >= 2:
            c, d = stack.pop()
            a, b = stack.pop()
            if token == "*":
                products = (a * c, a * d, b * c, b * d)
                result = min(products), max(products)
            elif token == "+":
                result = a + c, b + d
            elif token == "-":
                result = a - d, b - c
            else:
                op = min if token == "min" else max
                result = op(a, c), op(b, d)
        else:
            raise ValueError("Missing expression operand.")
        if not all(map(isfinite, result)):
            raise ValueError("Non-finite expression result.")
        stack.append(result)
    if len(stack) != 1:
        raise ValueError("Expected one expression result.")
    return stack[0]


class ParameterLink(BaseModel):
    """Set one node parameter to offset + scale times a named controller."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    controller: ControlName
    node: ControlName
    parameter: ControlName
    scale: float = Field(default=1.0, strict=True)
    offset: float = Field(default=0.0, strict=True)
    offset_frames: int = Field(default=0, strict=True, exclude_if=lambda v: v == 0)
    expression: Tuple[Token, ...] = Field(default=(), max_length=32, exclude_if=lambda v: not v)

    def limits(self, value: Animated) -> Interval:
        """Bound the expression over all curve keys and Bézier control points."""
        if isinstance(value, ScalarCurve):
            values = [p.value for k in value.keys for p in (k, k.incoming, k.outgoing) if p is not None]
            bounds = min(values), max(values)
        else:
            bounds = value, value
        lo, hi = _evaluate(self.expression, bounds, (0.0, 1.0))
        return self.offset + self.scale * lo, self.offset + self.scale * hi

    def sample_expression(
        self, value: Animated, progress: float, *, frame_count: Optional[int] = None
    ) -> float:
        """Sample the controller before applying the expression and affine mapping."""
        if self.offset_frames:
            check_progress(progress)
            if type(frame_count) is not int or frame_count < 1:
                raise ValueError("A frame offset requires a positive local frame count.")
            position = progress * frame_count
            # Recover exact frame indices for held keys after normalized clock conversion.
            if progress == round(position) / frame_count:
                position = round(position)
            shift = max(-frame_count, min(frame_count, self.offset_frames))
            progress = max(0, min(frame_count - 1, position - shift)) / frame_count
        x = resolve(value, progress)
        result = x
        if self.expression:
            result, _ = _evaluate(self.expression, (x, x), (progress, progress))
        return self.offset + self.scale * result

    def mapped(self, value: Animated) -> Animated:
        """Preserve hold flags, knot times and handle influences under an affine mapping."""
        if not isinstance(value, ScalarCurve):
            return self.offset + self.scale * value
        data = value.model_dump(exclude_none=True)
        for key in data["keys"]:
            for point in (key, key.get("incoming"), key.get("outgoing")):
                if point is not None:
                    point["value"] = self.offset + self.scale * point["value"]
        return ScalarCurve.model_validate(data)


def bind_parameter(target: BaseModel, name: str, value: Animated):
    """Write only declared scalar targets and reuse their original validators."""
    fields = dict(target)
    if isinstance(target, LightEffect) and name.startswith("params."):
        key = name.removeprefix("params.")
        previous = target.params.get(key)
        fields["params"] = {**target.params, key: value}
    elif isinstance(fields.get("transform"), Transform2D) and name.startswith("transform."):
        fields["transform"] = bind_parameter(fields["transform"], name.removeprefix("transform."), value)
        previous = None
    else:
        field = type(target).model_fields.get(name)
        if field is None or ScalarCurve not in get_args(field.annotation):
            raise ValueError(f"Expected an animated scalar target: {name}")
        previous = fields[name]
        fields[name] = value
    if isinstance(previous, ScalarCurve):
        raise ValueError(f"Remove the independent curve before linking {name}.")
    return type(target).model_validate(fields)
