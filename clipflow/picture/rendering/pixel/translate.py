"""Translate checked per-pixel functions to OpenCL C and to Python that Numba compiles.

Both targets use float32 and the same sampling helpers, so an effect looks the same with and without a GPU.
"""

import ast
from typing import Any

from clipflow.core.contracts.effects.pixel_code import PixelProgram, number

OPENCL = r"""
#define KR 0.299f
#define KB 0.114f
static float f_fract(float v) { return v - floor(v); }
static float f_clamp(float v, float lo, float hi) { return fmin(fmax(v, lo), hi); }
static float f_mix(float a, float b, float t) { return a + (b - a) * t; }
static float f_smooth(float lo, float hi, float v) {
    float t = lo == hi ? (v >= hi ? 1.0f : 0.0f) : f_clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static float f_step(float edge, float v) { return v >= edge ? 1.0f : 0.0f; }
static float f_luma(float r, float g, float b) { return 0.2126f * r + 0.7152f * g + 0.0722f * b; }
static float f_screen(float a, float b) { return a + b - a * b; }
static float f_mod(float a, float b) { return a - floor(a / b) * b; }
static float f_sign(float v) { return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f); }
static float f_hash(int x, int y) {
    uint h = (uint)x * 374761393u + (uint)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)((h ^ (h >> 16)) & 0xffffffu) / 16777215.0f;
}
static float f_noise(float x, float y) {
    float bx = floor(x), by = floor(y); int ix = (int)bx, iy = (int)by;
    float u = x - bx, v = y - by; u = u * u * (3.0f - 2.0f * u); v = v * v * (3.0f - 2.0f * v);
    return f_mix(f_mix(f_hash(ix, iy), f_hash(ix + 1, iy), u), f_mix(f_hash(ix, iy + 1), f_hash(ix + 1, iy + 1), u), v);
}
static int edge_reflect101(int i, int n) {
    if (i >= 0 && i < n) return i;
    if (n == 1) return 0;
    int m = 2 * (n - 1); i = abs(i) % m; return i < n ? i : m - i;
}
static int edge_reflect(int i, int n) {
    if (i >= 0 && i < n) return i;
    int m = 2 * n; i = i % m; if (i < 0) i += m; return i < n ? i : m - 1 - i;
}
static int edge_wrap(int i, int n) { i = i % n; return i < 0 ? i + n : i; }
static int edge_zero(int i, int n) { return i >= 0 && i < n ? i : -1; }
static float4 to_rgb(float4 c) {
    if (c.w <= 0.0f) return (float4)(0.0f);
    if (c.w != 1.0f) c.xyz /= c.w;
    float y = (c.x - 16.0f) / 219.0f;
    float r = y + (c.z - 128.0f) * (2.0f * (1.0f - KR) / 224.0f), b = y + (c.y - 128.0f) * (2.0f * (1.0f - KB) / 224.0f);
    float g = (y - KR * r - KB * b) / (1.0f - KR - KB);
    return (float4)(clamp((float3)(r, g, b), 0.0f, 1.0f), c.w);
}
static float4 to_yuva(float r, float g, float b, float a) {
    float y = KR * r + (1.0f - KR - KB) * g + KB * b;
    return (float4)((16.0f + 219.0f * y) * a, (128.0f + 112.0f * (b - y) / (1.0f - KB)) * a,
                    (128.0f + 112.0f * (r - y) / (1.0f - KR)) * a, a);
}
static float4 load_i420(__global const uchar* p, int w, int h, int x, int y) {
    if (x < 0 || y < 0) return (float4)(0.0f);
    int c = w * h + (y / 2) * (w / 2) + x / 2;
    return (float4)(p[y * w + x], p[c], p[c + (w / 2) * (h / 2)], 1.0f);
}
static float4 load_float(__global const float4* p, int w, int h, int x, int y) {
    return x < 0 || y < 0 ? (float4)(0.0f) : p[y * w + x];
}
"""

NUMBA = '''
import numpy as np
from math import atan2, ceil, cos, exp, floor, hypot, log, pi, pow, sin, sqrt, tan
from numba import njit

F = np.float32
OPTIONS = dict(nogil=True, error_model="numpy", fastmath={"contract", "reassoc", "nsz", "arcp", "afn"})
# LLVM inlines the helpers. Inlining them in Numba instead made one glow compile for 50 seconds.
SMALL = OPTIONS
KR, KB = F(0.299), F(0.114)

@njit(**SMALL)
def f_fract(v): return F(v - floor(v))
@njit(**SMALL)
def f_clamp(v, lo, hi):
    v = v if v > lo else lo
    return v if v < hi else hi
@njit(**SMALL)
def f_mix(a, b, t): return a + (b - a) * t
@njit(**SMALL)
def f_smooth(lo, hi, v):
    t = (F(1) if v >= hi else F(0)) if lo == hi else f_clamp((v - lo) / (hi - lo), F(0), F(1))
    return t * t * (F(3) - F(2) * t)
@njit(**SMALL)
def f_step(edge, v): return F(1) if v >= edge else F(0)
@njit(**SMALL)
def f_luma(r, g, b): return F(0.2126) * r + F(0.7152) * g + F(0.0722) * b
@njit(**SMALL)
def f_screen(a, b): return a + b - a * b
@njit(**SMALL)
def f_mod(a, b): return F(a - floor(a / b) * b)
@njit(**SMALL)
def f_sign(v): return F(1) if v > 0 else (F(-1) if v < 0 else F(0))
@njit(**SMALL)
def f_hash(x, y):
    h = np.uint32(np.uint32(x) * np.uint32(374761393) + np.uint32(y) * np.uint32(668265263))
    h = np.uint32(np.uint32(h ^ (h >> np.uint32(13))) * np.uint32(1274126177))
    return F((h ^ (h >> np.uint32(16))) & np.uint32(0xffffff)) / F(16777215)
@njit(**SMALL)
def f_noise(x, y):
    bx, by = floor(x), floor(y)
    ix, iy, u, v = int(bx), int(by), F(x - bx), F(y - by)
    u, v = u * u * (F(3) - F(2) * u), v * v * (F(3) - F(2) * v)
    return f_mix(f_mix(f_hash(ix, iy), f_hash(ix + 1, iy), u), f_mix(f_hash(ix, iy + 1), f_hash(ix + 1, iy + 1), u), v)
@njit(**SMALL)
def edge_reflect101(i, n):
    if 0 <= i < n: return i
    if n == 1: return 0
    m = 2 * (n - 1); i = abs(i) % m
    return i if i < n else m - i
@njit(**SMALL)
def edge_reflect(i, n):
    if 0 <= i < n: return i
    i = i % (2 * n)
    return i if i < n else 2 * n - 1 - i
@njit(**SMALL)
def edge_wrap(i, n): return i % n
@njit(**SMALL)
def edge_zero(i, n): return i if 0 <= i < n else -1
@njit(**SMALL)
def to_rgb(c0, c1, c2, a):
    k = F(1) / a if a > 0 else F(0)  # Selections instead of early returns let LLVM process several pixels at once.
    c0, c1, c2 = c0 * k, c1 * k, c2 * k
    y = (c0 - F(16)) / F(219)
    r = y + (c2 - F(128)) * (F(2) * (F(1) - KR) / F(224))
    b = y + (c1 - F(128)) * (F(2) * (F(1) - KB) / F(224))
    g = (y - KR * r - KB * b) / (F(1) - KR - KB)
    v = F(1) if a > 0 else F(0)
    return f_clamp(r, F(0), F(1)) * v, f_clamp(g, F(0), F(1)) * v, f_clamp(b, F(0), F(1)) * v, a
@njit(**SMALL)
def to_yuva(r, g, b, a):
    y = KR * r + (F(1) - KR - KB) * g + KB * b
    return ((F(16) + F(219) * y) * a, (F(128) + F(112) * (b - y) / (F(1) - KB)) * a,
            (F(128) + F(112) * (r - y) / (F(1) - KR)) * a, a)
@njit(**SMALL)
def load_i420(p, w, h, x, y):
    if x < 0 or y < 0: return F(0), F(0), F(0), F(0)
    c = w * h + (y // 2) * (w // 2) + x // 2
    return F(p[y * w + x]), F(p[c]), F(p[c + (w // 2) * (h // 2)]), F(1)
@njit(**SMALL)
def fetch_i420(p, w, h, x, y):
    c = w * h + (y >> 1) * (w >> 1) + (x >> 1)
    return F(p[y * w + x]), F(p[c]), F(p[c + (w >> 1) * (h >> 1)]), F(1)
@njit(**SMALL)
def fetch_float(p, w, h, x, y):
    i = 4 * (y * w + x)
    return p[i], p[i + 1], p[i + 2], p[i + 3]
@njit(**SMALL)
def load_float(p, w, h, x, y):
    if x < 0 or y < 0: return F(0), F(0), F(0), F(0)
    i = 4 * (y * w + x)
    return p[i], p[i + 1], p[i + 2], p[i + 3]
'''


def _samplers_c(kind: str, border: str, channels: int, index: int) -> str:
    """Emit exact and bilinear reads. A smaller picture is stretched to the canvas with clamped edges."""
    storage = "uchar" if kind == "i420" else "float4"
    load = "load_i420" if kind == "i420" else "load_float"
    convert = "to_rgb" if channels == 3 and kind != "rgba" else ""
    return f"""
static float4 at{index}(__global const {storage}* p, int w, int h, int W, int H, float x, float y) {{
    int small = w != W || h != H;
    if (small) {{ x = (x + 0.5f) * w / W - 0.5f; y = (y + 0.5f) * h / H - 0.5f; }}
    x = clamp(x, -16.0f * w, 16.0f * w); y = clamp(y, -16.0f * h, 16.0f * h);
    float bx = floor(x), by = floor(y), u = x - bx, v = y - by;
    int x0 = (int)bx, y0 = (int)by, x1 = x0 + 1, y1 = y0 + 1;
    if (small) {{ x0 = clamp(x0, 0, w - 1); x1 = clamp(x1, 0, w - 1); y0 = clamp(y0, 0, h - 1); y1 = clamp(y1, 0, h - 1); }}
    else {{ x0 = edge_{border}(x0, w); x1 = edge_{border}(x1, w); y0 = edge_{border}(y0, h); y1 = edge_{border}(y1, h); }}
    float4 top = mix({load}(p, w, h, x0, y0), {load}(p, w, h, x1, y0), u);
    float4 low = mix({load}(p, w, h, x0, y1), {load}(p, w, h, x1, y1), u);
    return {convert}(mix(top, low, v));
}}
static float4 px{index}(__global const {storage}* p, int w, int h, int W, int H, int x, int y) {{
    if (w != W || h != H) return at{index}(p, w, h, W, H, (float)x, (float)y);
    return {convert}({load}(p, w, h, x, y));
}}
"""


def spin_kernel(kind: str, precise: bool = False) -> str:
    """Accumulate a rotation arc using float or fixed-point affine offsets."""
    storage = "uchar" if kind == "i420" else "float4"
    coordinate = "float2" if precise else "int2"
    sample = "point" if precise else "convert_float2(point >> 5) / 32.0f"
    return OPENCL + _samplers_c(kind, "reflect101", 4, 0) + f"""
__kernel void run(__global float4* out, int W, int H, __global const {storage}* p,
                  __global const {coordinate}* offsets, int count) {{
    int x = get_global_id(0), y = get_global_id(1);
    float4 total = px0(p, W, H, W, H, x, y);
    for (int i = 0; i < count; i++) {{
        int start = i * (W + H);
        {coordinate} point = offsets[start + x] + offsets[start + W + y];
        float2 xy = {sample};
        total += at0(p, W, H, W, H, xy.x, xy.y);
    }}
    out[y * W + x] = total / (float)(count + 1);
}}
"""


def _samplers_py(kind: str, border: str, channels: int, index: int) -> str:
    fetch = "fetch_i420" if kind == "i420" else "fetch_float"
    # Only the zero border produces positions outside the picture.
    load = fetch if border != "zero" else fetch.replace("fetch", "load")
    convert = "to_rgb" if channels == 3 and kind != "rgba" else ""
    result = f"{convert}(c0, c1, c2, c3)" if convert else "c0, c1, c2, c3"
    return f'''
@njit(**SMALL)
def at{index}(p, w, h, W, H, x, y):
    small = w != W or h != H
    if small:
        x = (x + F(0.5)) * F(w) / F(W) - F(0.5); y = (y + F(0.5)) * F(h) / F(H) - F(0.5)
    x = f_clamp(x, F(-16 * w), F(16 * w)); y = f_clamp(y, F(-16 * h), F(16 * h))
    bx, by = floor(x), floor(y)
    u, v = F(x - bx), F(y - by)
    x0, y0 = int(bx), int(by)
    x1, y1 = x0 + 1, y0 + 1
    if small:
        x0, x1 = min(max(x0, 0), w - 1), min(max(x1, 0), w - 1)
        y0, y1 = min(max(y0, 0), h - 1), min(max(y1, 0), h - 1)
    else:
        x0, x1, y0, y1 = edge_{border}(x0, w), edge_{border}(x1, w), edge_{border}(y0, h), edge_{border}(y1, h)
    a0, a1, a2, a3 = {load}(p, w, h, x0, y0)
    b0, b1, b2, b3 = {load}(p, w, h, x1, y0)
    d0, d1, d2, d3 = {load}(p, w, h, x0, y1)
    e0, e1, e2, e3 = {load}(p, w, h, x1, y1)
    k0 = (F(1) - u) * (F(1) - v); k1 = u * (F(1) - v); k2 = (F(1) - u) * v; k3 = u * v
    c0 = a0 * k0 + b0 * k1 + d0 * k2 + e0 * k3
    c1 = a1 * k0 + b1 * k1 + d1 * k2 + e1 * k3
    c2 = a2 * k0 + b2 * k1 + d2 * k2 + e2 * k3
    c3 = a3 * k0 + b3 * k1 + d3 * k2 + e3 * k3
    return {result}
@njit(**SMALL)
def px{index}(p, w, h, W, H, x, y):
    if w != W or h != H:
        return at{index}(p, w, h, W, H, F(x), F(y))
    c0, c1, c2, c3 = {fetch}(p, w, h, x, y)
    return {result}
'''


# `parse_effect` already rejected any other kind of node in these places.
def _id(node) -> str:
    return node.id


def _items(node) -> list[ast.expr]:
    return node.elts


def _returned(function) -> ast.expr:
    return function.body[-1].value


class _Emitter:
    """Write expressions and statements for one target. `c` selects OpenCL C."""

    SYMBOLS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
               ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}

    def __init__(self, program: PixelProgram, function: ast.FunctionDef, images: tuple[str, ...], c: bool) -> None:
        self.program, self.function, self.images, self.c = program, function, list(images), c
        self.args = [arg.arg for arg in function.args.args]
        changed = {n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.exact = bool(images) and not changed & {"x", "y"}
        self.locals = sorted(changed)
        self.count = 0

    def constant(self, value: float) -> str:
        return f"{float(value)!r}f" if self.c else f"F({float(value)!r})"

    def name(self, name: str) -> str:
        return "v_" + name

    def value(self, node) -> str:
        if isinstance(node, ast.Constant):
            return self.constant(number(node))
        if isinstance(node, ast.Name):
            return self.name(node.id)
        if isinstance(node, ast.BinOp):
            a, b = self.value(node.left), self.value(node.right)
            if isinstance(node.op, ast.Mod):
                return f"f_mod({a}, {b})"
            if isinstance(node.op, ast.Pow):
                return f"pow({a}, {b})" if self.c else f"F(pow({a}, {b}))"
            return f"({a} {self.SYMBOLS[type(node.op)]} {b})"
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return self.boolean(f"!{self.test(node.operand)}" if self.c else f"not {self.test(node.operand)}")
            return f"({'-' if isinstance(node.op, ast.USub) else '+'}{self.value(node.operand)})"
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return self.boolean(self.test(node))
        if isinstance(node, ast.IfExp):
            test, yes, no = self.test(node.test), self.value(node.body), self.value(node.orelse)
            return f"({test} ? {yes} : {no})" if self.c else f"({yes} if {test} else {no})"
        name, args = node.func.id, [self.value(arg) for arg in node.args]
        if name in ("min", "max"):
            result = args[0]
            for arg in args[1:]:
                result = f"f{name}({result}, {arg})" if self.c else f"{name}({result}, {arg})"
            return result
        if name in self.program.helpers:
            return f"u_{name}({', '.join([*args, self.context()])})"
        if name in ("fract", "clamp", "mix", "smooth", "step", "luma", "screen", "noise", "sign"):
            return f"f_{name}({', '.join(args)})"
        if name == "round":
            return f"floor({args[0]} + 0.5f)" if self.c else f"F(floor({args[0]} + F(0.5)))"
        name = {"abs": "fabs"}.get(name, name) if self.c else name
        return f"{name}({', '.join(args)})" if self.c else f"F({name}({', '.join(args)}))"

    def boolean(self, test: str) -> str:
        return f"({test} ? 1.0f : 0.0f)" if self.c else f"(F(1) if {test} else F(0))"

    def test(self, node) -> str:
        if isinstance(node, ast.Compare):
            return f"({self.value(node.left)} {self.SYMBOLS[type(node.ops[0])]} {self.value(node.comparators[0])})"
        if isinstance(node, ast.BoolOp):
            words = {ast.And: "&&", ast.Or: "||"} if self.c else {ast.And: "and", ast.Or: "or"}
            return "(" + f" {words[type(node.op)]} ".join(map(self.test, node.values)) + ")"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"(!{self.test(node.operand)})" if self.c else f"(not {self.test(node.operand)})"
        return f"({self.value(node)} != {self.constant(0)})"

    def context(self) -> str:
        return ", ".join(self.name(n) for n in (*self.program.controls, "width", "height", "time", "frame", "pi"))

    def sample(self, node) -> str:
        index = self.images.index(node.func.id)
        place = f"i{index}, w{index}, h{index}, W, H"
        if self.exact and all(isinstance(a, ast.Name) and a.id == n for a, n in zip(node.args, "xy")):
            return f"px{index}({place}, X, Y)"
        return f"at{index}({place}, {self.value(node.args[0])}, {self.value(node.args[1])})"

    def is_sample(self, node) -> bool:
        return isinstance(node, ast.Call) and _id(node.func) in self.images

    def block(self, statements, pad: str) -> list[str]:
        lines = []
        end = ";" if self.c else ""
        for node in statements:
            if isinstance(node, ast.Expr):
                continue
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
                names = [self.name(_id(n)) for n in node.targets[0].elts]
                self.count += 1
                if self.is_sample(node.value):
                    if self.c:
                        lines.append(f"{pad}float4 t{self.count} = {self.sample(node.value)};")
                        lines += [f"{pad}{n} = t{self.count}.{field};" for n, field in zip(names, "xyzw")]
                    else:
                        lines.append(f"{pad}{', '.join([*names, *['_unused'] * (4 - len(names))])} = {self.sample(node.value)}")
                else:
                    values = [self.value(v) for v in _items(node.value)]
                    if self.c:
                        lines += [f"{pad}float t{self.count}_{i} = {v};" for i, v in enumerate(values)]
                        lines += [f"{pad}{n} = t{self.count}_{i};" for i, n in enumerate(names)]
                    else:
                        lines.append(f"{pad}{', '.join(names)} = {', '.join(values)}")
            elif isinstance(node, ast.Assign):
                lines.append(f"{pad}{self.name(_id(node.targets[0]))} = {self.value(node.value)}{end}")
            elif isinstance(node, ast.AugAssign):
                joined = ast.BinOp(node.target, node.op, node.value)
                lines.append(f"{pad}{self.name(_id(node.target))} = {self.value(joined)}{end}")
            elif isinstance(node, ast.If):
                lines.append(f"{pad}if {self.test(node.test)}" + (" {" if self.c else ":"))
                lines += self.block(node.body, pad + "    ") or [pad + "    " + ("" if self.c else "pass")]
                if node.orelse:
                    lines.append(pad + ("} else {" if self.c else "else:"))
                    lines += self.block(node.orelse, pad + "    ") or [pad + "    " + ("" if self.c else "pass")]
                if self.c:
                    lines.append(pad + "}")
            elif isinstance(node, ast.For):
                self.count += 1
                loop: Any = node.iter  # Checked to be range(number).
                index, times = f"n{self.count}", int(number(loop.args[0]))
                name = self.name(_id(node.target))
                lines.append(f"{pad}for (int {index} = 0; {index} < {times}; {index}++) {{" if self.c
                             else f"{pad}for {index} in range({times}):")
                lines.append(f"{pad}    {name} = " + (f"(float){index};" if self.c else f"F({index})"))
                lines += self.block(node.body, pad + "    ")
                if self.c:
                    lines.append(pad + "}")
        return lines

    def start(self) -> list[str]:
        """Give every local a value, so both targets agree on names set in only one branch."""
        names = [self.name(n) for n in self.locals if n not in self.args]
        if self.c:
            return [f"    float {n} = 0.0f;" for n in names]
        return [f"    {n} = F(0)" for n in names]


def _helper(program: PixelProgram, name: str, c: bool) -> str:
    function = program.helpers[name]
    emit = _Emitter(program, function, (), c)
    context = [emit.name(n) for n in (*program.controls, "width", "height", "time", "frame", "pi")]
    args = [*map(emit.name, emit.args), *context]
    lines = [*emit.start(), *emit.block(function.body[:-1], "    ")]
    result = emit.value(_returned(function))
    if c:
        return "\n".join([f"static float u_{name}({', '.join('float ' + a for a in args)}) {{", *lines, f"    return {result};", "}"])
    return "\n".join(["@njit(**SMALL)", f"def u_{name}({', '.join(args)}):", *lines, f"    return F({result})"])


def kernel(program: PixelProgram, name: str, kinds: tuple[str, ...], *, border: str = "reflect101",
           encode: bool = False, c: bool) -> str:
    """Return complete source of one pass as a function called `run`.

    Args:
        kinds: Storage of each input picture in argument order.
        encode: Mix an RGB result over its first input and store it as premultiplied YUVA.
    """
    function = program.passes[name]
    images = tuple(arg.arg for arg in function.args.args[2:])
    emit = _Emitter(program, function, images, c)
    samplers = _samplers_c if c else _samplers_py
    parts = [OPENCL if c else NUMBA, *(samplers(kind, border, program.channels, i) for i, kind in enumerate(kinds))]
    parts += [_helper(program, helper, c) for helper in program.helpers]
    uniforms = ["time", "frame", "mix", *program.controls]
    result = _returned(function)
    pad = "    " if c else "            "
    body = [line if c else "        " + line for line in emit.start()]
    body += emit.block(function.body[:-1], pad)
    if emit.is_sample(result):
        body.append(f"{pad}float4 q = {emit.sample(result)};" if c else f"{pad}q0, q1, q2, q3 = {emit.sample(result)}")
    else:
        values = [emit.value(v) for v in _items(result)]
        values += ["1.0f" if c else "F(1)"] * (4 - len(values))
        body.append(f"{pad}float4 q = (float4)({', '.join(values)});" if c else f"{pad}q0, q1, q2, q3 = {', '.join(values)}")
    if encode and c:
        body += ["    float4 s = px0(i0, w0, h0, W, H, X, Y);",
                 "    q.xyz = fmin(fmax(q.xyz, 0.0f), 1.0f);",
                 "    q = to_yuva(f_mix(s.x, q.x, v_mix), f_mix(s.y, q.y, v_mix), f_mix(s.z, q.z, v_mix), s.w);"]
    elif encode:
        body += [f"{pad}s0, s1, s2, s3 = px0(i0, w0, h0, W, H, X, Y)",
                 f"{pad}q0, q1, q2 = f_clamp(q0, F(0), F(1)), f_clamp(q1, F(0), F(1)), f_clamp(q2, F(0), F(1))",
                 f"{pad}q0, q1, q2, q3 = to_yuva(f_mix(s0, q0, v_mix), f_mix(s1, q1, v_mix), f_mix(s2, q2, v_mix), s3)"]
    if c:
        inputs = [f"__global const {'uchar' if k == 'i420' else 'float4'}* i{i}, int w{i}, int h{i}" for i, k in enumerate(kinds)]
        head = [f"__kernel void run(__global float4* out, int W, int H, __constant float* u, {', '.join(inputs)}) {{",
                "    int X = get_global_id(0), Y = get_global_id(1);",
                "    float v_x = (float)X, v_y = (float)Y, v_width = (float)W, v_height = (float)H, v_pi = 3.14159265f;",
                *[f"    float v_{n} = u[{i}];" for i, n in enumerate(uniforms)]]
        return "\n".join([*parts, *head, *body, "    out[Y * W + X] = q;", "}"])
    pictures = ", ".join(f"i{i}, w{i}, h{i}" for i in range(len(kinds)))
    head = ["@njit(**OPTIONS)", f"def run(top, end, out, W, H, u, {pictures}):",
            "    v_width, v_height, v_pi = F(W), F(H), F(pi)", *[f"    v_{n} = u[{i}]" for i, n in enumerate(uniforms)],
            "    for Y in range(top, end):", "        for X in range(W):", f"{pad}v_x, v_y = F(X), F(Y)"]
    tail = [f"{pad}o = 4 * (Y * W + X)", *[f"{pad}out[o + {i}] = q{i}" for i in range(4)]]
    return "\n".join([*parts, *head, *body, *tail])
