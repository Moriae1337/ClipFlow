"""Parse picture effects written as small Python functions that run once per pixel.

The text is data: it is checked here and translated to OpenCL or Numba later, never executed as Python.
It has no imports, attributes, files or unbounded loops.
"""

import ast
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.effects.effect_sampling import Animated, check_canvas, resolve
from clipflow.core.contracts.scalar_curve import key_values

MAX_SOURCE = 12_000
MAX_LOOP = 64
# Estimated operations per pixel. A frame that keeps a laptop GPU busy for seconds can reset its driver.
MAX_COST = 6_000
SAMPLE_COST = 12

# Function name to its smallest and largest number of arguments.
FUNCTIONS = {
    **dict.fromkeys(("abs", "sqrt", "sin", "cos", "tan", "exp", "log", "floor", "ceil", "round", "fract", "sign"), (1, 1)),
    **dict.fromkeys(("atan2", "pow", "hypot", "step", "screen", "noise"), (2, 2)),
    **dict.fromkeys(("clamp", "mix", "smooth", "luma"), (3, 3)),
    **dict.fromkeys(("min", "max"), (2, 6)),
}
VALUES = ("width", "height", "time", "frame", "pi")
_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)
_COMPARISONS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


class PixelCodeError(ValueError):
    """Point to the line of the effect that must change."""

    def __init__(self, node, message: str) -> None:
        super().__init__(f"Line {getattr(node, 'lineno', 1)}: {message}")


@dataclass(frozen=True)
class PixelControl:
    """Default and allowed range of one parameter in per-pixel code."""

    default: float
    low: float
    high: float


@dataclass(frozen=True, eq=False)
class Step:
    """One picture pass or blur in `effect`. `amount` is the blur radius expression."""

    output: str
    function: str
    images: tuple[str, ...]
    amount: Optional[ast.expr] = None


@dataclass(frozen=True, eq=False)
class PixelProgram:
    """Checked source with its controls, scalar helpers, per-pixel passes and ordered steps."""

    source: str
    channels: int
    controls: dict[str, PixelControl]
    helpers: dict[str, ast.FunctionDef]
    passes: dict[str, ast.FunctionDef]
    steps: tuple[Step, ...]

    def values(self, params: dict[str, float]) -> dict[str, float]:
        """Fill defaults and reject unknown names or values outside a control's range."""
        unknown = set(params) - set(self.controls)
        if unknown:
            raise ValueError(f"Unknown controls {sorted(unknown)}. This effect has {sorted(self.controls)}.")
        result = {}
        for name, spec in self.controls.items():
            value = float(params.get(name, spec.default))
            if not math.isfinite(value) or not spec.low - 1e-9 <= value <= spec.high + 1e-9:
                raise ValueError(f"{name} must stay within [{spec.low}, {spec.high}], received {value}.")
            result[name] = min(spec.high, max(spec.low, value))
        return result


def number(node: ast.expr) -> float:
    """Read a signed numeric literal."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, -1
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
            node.value, bool) and math.isfinite(node.value):
        return float(sign * node.value)
    raise PixelCodeError(node, "expected a plain number.")


class _Body:
    """Check one function and estimate its work per pixel."""

    def __init__(self, function, known, images, helpers, channels):
        self.known = set(known)
        self.images = images
        self.helpers = helpers
        self.channels = channels
        self.locals = {arg.arg for arg in function.args.args} - set(images)
        self.function = function

    def expression(self, node) -> int:
        def inner(*nodes):
            return sum(map(self.expression, nodes))

        if isinstance(node, ast.Constant):
            number(node)
            return 0
        if isinstance(node, ast.Name):
            if node.id in self.images:
                raise PixelCodeError(node, f"read {node.id} as r, g, b = {node.id}(x, y).")
            if node.id not in self.known and node.id not in self.locals:
                raise PixelCodeError(node, f"{node.id} is not defined.")
            return 0
        if isinstance(node, ast.BinOp) and isinstance(node.op, _OPERATORS):
            return inner(node.left, node.right) + (8 if isinstance(node.op, (ast.Pow, ast.Mod)) else 1)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            return inner(node.operand) + 1
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], _COMPARISONS):
            return inner(node.left, node.comparators[0]) + 1
        if isinstance(node, ast.BoolOp):
            return inner(*node.values) + 1
        if isinstance(node, ast.IfExp):
            return inner(node.test, node.body, node.orelse) + 1
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if any(isinstance(arg, ast.Starred) for arg in node.args):
                raise PixelCodeError(node, "pass arguments one by one.")
            if name in self.images:
                raise PixelCodeError(node, f"assign the picture sample first: r, g, b = {name}(x, y).")
            if name in self.helpers:
                helper, cost = self.helpers[name]
                low = high = len(helper.args.args)
            elif name in FUNCTIONS:
                (low, high), cost = FUNCTIONS[name], 30 if name == "noise" else 6
            else:
                raise PixelCodeError(node, f"{name} is not available. Use {', '.join(sorted(FUNCTIONS))}.")
            if not low <= len(node.args) <= high:
                raise PixelCodeError(node, f"{name} takes {low if low == high else f'{low} to {high}'} arguments.")
            return inner(*node.args) + cost
        raise PixelCodeError(node, "only numbers, names, arithmetic, comparisons, a if b else c and math calls work here.")

    def sample(self, node) -> int:
        """Check `image(x, y)` and return its work."""
        if node.keywords or len(node.args) != 2:
            raise PixelCodeError(node, f"{node.func.id} takes the pixel position x, y.")
        return sum(map(self.expression, node.args)) + SAMPLE_COST

    def is_sample(self, node) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.images

    def _define(self, target) -> None:
        if not isinstance(target, ast.Name):
            raise PixelCodeError(target, "assign to a simple name.")
        if target.id in self.images or target.id in self.known or target.id in FUNCTIONS or target.id.startswith("_"):
            raise PixelCodeError(target, f"choose another name than {target.id}.")
        self.locals.add(target.id)

    def block(self, statements) -> int:
        cost = 0
        for node in statements:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Tuple):
                    names = target.elts
                    if self.is_sample(node.value):
                        if len(names) != self.channels:
                            raise PixelCodeError(node, f"a picture sample has {self.channels} values.")
                        cost += self.sample(node.value)
                    elif isinstance(node.value, ast.Tuple) and len(node.value.elts) == len(names):
                        cost += sum(map(self.expression, node.value.elts))
                    else:
                        raise PixelCodeError(node, "unpack a picture sample or the same number of values.")
                    for name in names:
                        self._define(name)
                else:
                    cost += self.expression(node.value)
                    self._define(target)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, _OPERATORS):
                self.expression(node.target)
                cost += self.expression(node.value) + 1
                self._define(node.target)
            elif isinstance(node, ast.If):
                cost += self.expression(node.test) + self.block(node.body) + self.block(node.orelse)
            elif isinstance(node, ast.For):
                count = node.iter
                if (node.orelse or not isinstance(count, ast.Call) or not isinstance(count.func, ast.Name)
                        or count.func.id != "range" or count.keywords or len(count.args) != 1):
                    raise PixelCodeError(node, "loop with for i in range(N) and a plain number N.")
                times = number(count.args[0])
                if times != int(times) or not 1 <= times <= MAX_LOOP:
                    raise PixelCodeError(node, f"N must be a whole number from 1 to {MAX_LOOP}.")
                self._define(node.target)
                cost += int(times) * (self.block(node.body) + 1)
            else:
                raise PixelCodeError(node, "only assignments, if and for i in range(N) work before the final return.")
        return cost

    def check(self) -> int:
        """Return the work per pixel after checking the only, final return."""
        body = self.function.body
        if not isinstance(body[-1], ast.Return) or body[-1].value is None:
            raise PixelCodeError(body[-1], f"end {self.function.name} with one return.")
        cost, result = self.block(body[:-1]), body[-1].value
        if not self.images:
            return cost + self.expression(result)
        if self.is_sample(result):
            return cost + self.sample(result)
        if not isinstance(result, ast.Tuple) or len(result.elts) != self.channels:
            raise PixelCodeError(result, f"return {self.channels} values.")
        return cost + sum(map(self.expression, result.elts))


def _arguments(function: ast.FunctionDef) -> list[str]:
    args = function.args
    if args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults or function.decorator_list:
        raise PixelCodeError(function, "use plain positional arguments without defaults or decorators.")
    return [arg.arg for arg in args.args]


def _steps(effect: ast.FunctionDef, passes, known) -> tuple[Step, ...]:
    """Read `effect` as ordered calls whose arguments are earlier pictures."""
    source = _arguments(effect)
    if len(source) != 1:
        raise PixelCodeError(effect, "write def effect(src): with one picture.")
    images, steps = set(source), []
    for position, node in enumerate(effect.body):
        last = position == len(effect.body) - 1
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and not last:
            continue
        if last and isinstance(node, ast.Return):
            output, call = "", node.value
        elif not last and isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            output, call = node.targets[0].id, node.value
        else:
            raise PixelCodeError(node, "effect may only assign passes to names and end with a returned pass.")
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords:
            raise PixelCodeError(node, "call one of your passes or blur(picture, radius).")
        name, args = call.func.id, call.args
        amount = None
        if name == "blur" and len(args) == 2:
            args, amount = args[:1], args[1]
            _Body(effect, known, set(), {}, 3).expression(amount)
            if not output:
                raise PixelCodeError(node, "return a pass. Blurred pictures have a smaller size.")
        elif name not in passes:
            raise PixelCodeError(node, f"{name} is not a pass. Define it, or use blur(picture, radius).")
        elif len(args) != len(passes[name].args.args) - 2:
            raise PixelCodeError(node, f"{name} takes {len(passes[name].args.args) - 2} pictures.")
        names = []
        for arg in args:
            if not isinstance(arg, ast.Name) or arg.id not in images:
                raise PixelCodeError(arg, "pass a picture made earlier in effect.")
            names.append(arg.id)
        if name == "blur" and names[0] == source[0]:
            raise PixelCodeError(node, "blur a picture returned by one of your passes, not src itself.")
        steps.append(Step(output, name, tuple(names), amount))
        images.add(output)
    # The backend stores the source under one fixed name.
    return tuple(Step(s.output, s.function, tuple("src" if i == source[0] else i for i in s.images), s.amount) for s in steps)


@lru_cache(maxsize=256)
def parse_effect(source: str, channels: int = 3) -> PixelProgram:
    """Check an effect and return its passes.

    Args:
        channels: Three for RGB effects, four for built-in passes on native layer channels.

    Raises:
        PixelCodeError: With the first line that needs a change.
    """
    if len(source) > MAX_SOURCE:
        raise ValueError(f"Keep the effect under {MAX_SOURCE} characters.")
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise PixelCodeError(error, f"{error.msg}.") from None
    controls, functions = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.FunctionDef):
            name = node.name
            if name in functions or name in controls or name in FUNCTIONS or name in VALUES or name in ("blur", "control"):
                raise PixelCodeError(node, f"{name} is already used.")
            functions[name] = node
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
              and node.value.func.id == "control" and len(node.value.args) == 3 and not node.value.keywords):
            name, spec = node.targets[0].id, PixelControl(*map(number, node.value.args))
            if name in controls or name in functions or name in FUNCTIONS or name in VALUES or name.startswith("_"):
                raise PixelCodeError(node, f"{name} is already used.")
            if not spec.low <= spec.default <= spec.high:
                raise PixelCodeError(node, "write control(default, lowest, highest).")
            controls[name] = spec
        else:
            raise PixelCodeError(node, "use name = control(default, lowest, highest) and def at the top level.")
    effect = functions.pop("effect", None)
    if effect is None:
        raise ValueError("Add def effect(src): that returns a pass.")
    known = {*controls, *VALUES}
    helpers: dict[str, tuple[ast.FunctionDef, int]] = {}
    passes: dict[str, ast.FunctionDef] = {}
    cost: dict[str, int] = {}
    for name, function in functions.items():
        args = _arguments(function)
        if len(set(args)) != len(args) or any(arg in known or arg in FUNCTIONS or arg.startswith("_") for arg in args):
            raise PixelCodeError(function, "give arguments their own names.")
        images = set(args[2:]) if args[:2] == ["x", "y"] and isinstance(
            function.body[-1], ast.Return) and _returns_picture(function.body[-1], args[2:]) else set()
        work = _Body(function, known, images, helpers, channels).check()
        if images:
            passes[name], cost[name] = function, work
        else:
            # Later functions may call earlier helpers, so recursion is impossible.
            helpers[name] = (function, work)
    steps = _steps(effect, passes, known)
    total = sum(cost.get(step.function, 200) for step in steps)
    if total > MAX_COST:
        raise ValueError(f"The effect needs about {total} operations per pixel. Keep it under {MAX_COST}: "
                         "shorten loops or blur a pass instead of averaging many samples.")
    return PixelProgram(source, channels, controls, {k: v[0] for k, v in helpers.items()}, passes, steps)


def _returns_picture(last: ast.Return, images) -> bool:
    result = last.value
    return bool(images) and (isinstance(result, ast.Tuple) or isinstance(result, ast.Call)
                             and isinstance(result.func, ast.Name) and result.func.id in images)


@dataclass(frozen=True)
class PixelSample:
    """Per-pixel code with its parameters on one frame."""

    code: str
    params: dict[str, float] = field(default_factory=dict)
    mix: float = 1.0


class PixelEffect(BaseModel):
    """Run your own per-pixel code. params set or animate the controls it declares."""

    # The code is part of the plan, so a changed effect also changes the cached picture's key.
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["pixel_code"] = "pixel_code"
    code: str = Field(min_length=1, max_length=MAX_SOURCE)
    params: dict[str, Animated] = Field(default_factory=dict)
    mix: Animated = 1.0

    @model_validator(mode="after")
    def validate_code(self) -> "PixelEffect":
        program = parse_effect(self.code)
        for name, value in self.params.items():
            for number in key_values(value):
                program.values({name: number})
        if any(not 0 <= number <= 1 for number in key_values(self.mix)):
            raise ValueError("mix must stay within [0, 1].")
        return self

    def sample(self, progress: float, *, width: int, height: int) -> PixelSample:
        """Resolve curves at one frame and reject overshoot outside a control's range."""
        check_canvas(width, height)
        params = {name: resolve(value, progress) for name, value in self.params.items()}
        mix = min(1.0, max(0.0, resolve(self.mix, progress)))
        return PixelSample(self.code, parse_effect(self.code).values(params), mix)
