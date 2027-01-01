"""Ten fast effects for scripts that draw their own frames.

Every function takes a BGR uint8 picture and returns a new one, so calls can be chained in any order. Sizes and
offsets are fractions of the picture's short side unless a parameter says otherwise. Angles are degrees, clockwise
from the right.
"""

from collections.abc import Callable
from functools import lru_cache
from math import ceil, cos, exp, log2, pi, radians, sin

import cv2
import numpy as np
from numpy.typing import ArrayLike

_EDGE = cv2.BORDER_REFLECT_101
_NOISE = 512


def _short(image: np.ndarray) -> int:
    return min(image.shape[:2])


def _warp(image: np.ndarray, matrix: ArrayLike, flags: int = cv2.INTER_LINEAR) -> np.ndarray:
    return cv2.warpAffine(image, np.asarray(matrix, np.float64), image.shape[1::-1], flags=flags, borderMode=_EDGE)


def _pose(image: np.ndarray, scale: float, rotate: float, center: tuple[float, float], x: float = 0.0,
          y: float = 0.0) -> np.ndarray:
    """Return the matrix that scales and turns around `center`, then moves by `x`, `y` pixels."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((center[0] * (width - 1), center[1] * (height - 1)), -rotate, scale)
    matrix[:, 2] += np.array((x, y))
    return matrix


def _smear(image: np.ndarray, reach: float, step: Callable[[float], np.ndarray]) -> np.ndarray:
    """Average evenly spaced poses along a path. Each pass doubles their number, so 64 poses cost 7 warps.

    Args:
        reach: Longest path of any pixel, in pixels.
        step: Return the matrix for a signed part of the path, from -0.5 to 0.5.
    """
    if reach < 0.5:
        return image.copy()
    # Later passes move one copy only, by turns forward and back. The first pass cancels the offset they leave.
    moves = [0.5 / (-2) ** n for n in range(1, max(1, ceil(log2(reach / 1.5))))]
    center = -sum(moves) / 2
    image = cv2.addWeighted(_warp(image, step(center + 0.25)), 0.5, _warp(image, step(center - 0.25)), 0.5, 0)
    for move in moves:
        image = cv2.addWeighted(image, 0.5, _warp(image, step(move)), 0.5, 0)
    return image


def _streak(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Average along a mostly horizontal line: slant the picture until the line is level, then box-blur its rows."""
    height, width = image.shape[:2]
    span = max(1, round(abs(dx))) | 1
    slope = dy / dx
    if abs(slope) * width < 0.5:
        return cv2.blur(image, (span, 1), borderType=_EDGE)
    pad = span // 2
    top = slope * (width + pad) if slope > 0 else -slope * pad
    rows = height + ceil(abs(slope) * (width + 2 * pad)) + 1
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    level = cv2.warpAffine(image, np.array([[1, 0, -pad], [slope, 1, -top - slope * pad]]), (width + 2 * pad, rows),
                           flags=flags, borderMode=_EDGE)
    return cv2.warpAffine(cv2.blur(level, (span, 1)), np.array([[1, 0, pad], [-slope, 1, top]]), (width, height),
                          flags=flags)


@lru_cache(maxsize=8)
def _smooth_noise(seed: int, cells: int) -> np.ndarray:
    """Make a seamless tile of soft noise from -1 to 1 with about `cells` bumps on a side."""
    raw = np.random.default_rng(seed).standard_normal((_NOISE, _NOISE)).astype(np.float32)
    sigma = _NOISE / cells / 3
    pad = min(_NOISE, ceil(3 * sigma))
    noise = cv2.GaussianBlur(np.pad(raw, pad, mode="wrap"), (0, 0), sigma)[pad:-pad, pad:-pad]
    return noise / np.abs(noise).max()


@lru_cache(maxsize=8)
def _grain_tile(height: int, width: int, amount: float, size: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    small = rng.standard_normal((ceil((height + 128) / size), ceil((width + 128) / size))).astype(np.float32)
    noise = cv2.resize(small, (width + 128, height + 128), interpolation=cv2.INTER_CUBIC)
    strength = amount * 255 / max(float(noise.std()), 1e-6)
    return cv2.merge([np.rint(noise * strength + 128).clip(0, 255).astype(np.uint8)] * 3)


def blend(before: np.ndarray, after: np.ndarray, mask: np.ndarray | float) -> np.ndarray:
    """Show `after` where the H×W uint8 mask is 255, or everywhere at a strength from 0 to 1."""
    if isinstance(mask, (int, float)):
        return cv2.addWeighted(after, mask, before, 1 - mask, 0)
    weight = mask.astype(np.float32) / 255
    return cv2.blendLinear(after, before, weight, 1 - weight)


def transform(
    image: np.ndarray, scale: float = 1.0, rotate: float = 0.0, x: float = 0.0, y: float = 0.0,
    center: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Zoom, turn and move the picture. Mirrored edges fill the gaps."""
    size = _short(image)
    return _warp(image, _pose(image, scale, rotate, center, x * size, y * size), cv2.INTER_CUBIC)


def shake(
    image: np.ndarray, frame: int, amount: float = 0.02, rotate: float = 0.6, speed: float = 0.35,
    decay: float = 0.0, seed: int = 0,
) -> np.ndarray:
    """Shake like a hand-held camera, or like an impact when `decay` is above 0.

    Args:
        frame: Frames since the shake began.
        speed: Swings per frame, up to 0.5.
        decay: Share of strength lost on each frame, for example 0.15 for a hit.
    """
    phase = np.random.default_rng(seed).uniform(0, 2 * pi, (3, 3))
    swing = [sum(sin(2 * pi * speed * rate * frame + p) / rate for rate, p in zip((1, 0.61, 0.37), row)) / 5.3
             for row in phase]
    power = exp(-decay * frame)
    # Zoom in just enough to keep mirrored edges out of view.
    size = _short(image) * amount * power
    return _warp(image, _pose(image, 1 + 2 * amount * power, rotate * swing[2] * power, (0.5, 0.5),
                              size * swing[0], size * swing[1]))


def blur(image: np.ndarray, radius: float = 0.01) -> np.ndarray:
    """Soften evenly. `radius` is the Gaussian sigma."""
    sigma = radius * _short(image)
    if sigma < 0.2:
        return image.copy()
    factor = max(1, int(sigma / 3))
    if factor == 1:
        return cv2.GaussianBlur(image, (0, 0), sigma)
    height, width = image.shape[:2]
    small = cv2.resize(image, (ceil(width / factor), ceil(height / factor)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / factor)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def motion_blur(image: np.ndarray, length: float = 0.05, angle: float = 0.0) -> np.ndarray:
    """Smear along a line, for whips, dashes and hits."""
    reach = length * _short(image)
    dx, dy = reach * cos(radians(angle)), reach * sin(radians(angle))
    if abs(reach) < 0.5:
        return image.copy()
    if abs(dy) > abs(dx):
        return cv2.transpose(_streak(cv2.transpose(image), dy, dx))
    return _streak(image, dx, dy)


def radial_blur(
    image: np.ndarray, zoom: float = 0.1, spin: float = 0.0, center: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Smear outward by a share of the distance to `center`, around it by `spin` degrees, or both."""
    reach = max(image.shape[:2]) * (abs(zoom) + abs(radians(spin)))
    return _smear(image, reach, lambda part: _pose(image, (1 + zoom) ** part, spin * part, center))


def glow(
    image: np.ndarray, strength: float = 0.6, radius: float = 0.03, threshold: float = 0.7,
    tint: tuple[float, float, float] = (255, 255, 255),
) -> np.ndarray:
    """Let bright areas spill light around them. `tint` is BGR."""
    height, width = image.shape[:2]
    factor = max(1, min(8, int(radius * _short(image) / 3)))
    small = cv2.resize(image, (ceil(width / factor), ceil(height / factor)), interpolation=cv2.INTER_AREA)
    light = small.astype(np.float32) / 255
    excess = (light.max(axis=2, keepdims=True) - threshold) / max(1 - threshold, 1e-3)
    light *= np.clip(excess, 0, 1) * np.asarray(tint, np.float32) / 255
    sigma = max(radius * _short(image) / factor, 0.3)
    halo: np.ndarray = (cv2.GaussianBlur(light, (0, 0), sigma) + cv2.GaussianBlur(light, (0, 0), sigma / 3)) / 2
    halo = np.rint(np.clip(halo * strength, 0, 1) * 255).astype(np.uint8)
    halo = cv2.resize(halo, (width, height), interpolation=cv2.INTER_LINEAR)
    # Screen keeps detail in highlights that adding would clip.
    return cv2.add(image, cv2.multiply(halo, cv2.bitwise_not(image), scale=1 / 255))


def rgb_split(image: np.ndarray, amount: float = 0.006, angle: float = 0.0, radial: bool = False) -> np.ndarray:
    """Pull red and blue apart along a line, or toward the corners like a cheap lens when `radial`."""
    blue, green, red = cv2.split(image)
    if radial:
        far, near = _pose(image, 1 + amount, 0, (0.5, 0.5)), _pose(image, 1 / (1 + amount), 0, (0.5, 0.5))
    else:
        dx, dy = (amount * _short(image) * f(radians(angle)) for f in (cos, sin))
        far, near = (np.array([[1, 0, s * dx], [0, 1, s * dy]]) for s in (1, -1))
    return cv2.merge([_warp(blue, near), green, _warp(red, far)])


def grade(
    image: np.ndarray, exposure: float = 0.0, contrast: float = 1.0, saturation: float = 1.0, warmth: float = 0.0,
    lift: float = 0.0,
) -> np.ndarray:
    """Set brightness in stops, contrast around middle gray, saturation, warmth from -1 to 1 and raised blacks."""
    if saturation != 1:
        luma = np.array([0.0722, 0.7152, 0.2126])
        image = cv2.transform(image, np.eye(3) * saturation + (1 - saturation) * luma)
    tone = np.arange(256, dtype=np.float32) / 255
    gains = np.array([1 - 0.2 * warmth, 1, 1 + 0.2 * warmth], np.float32)
    curve = (tone[:, None] * gains * 2**exposure - 0.5) * contrast + 0.5
    curve = lift + curve * (1 - lift)
    return cv2.LUT(image, np.rint(curve.clip(0, 1) * 255).astype(np.uint8)[None])


def grain(image: np.ndarray, frame: int, amount: float = 0.03, size: float = 1.5) -> np.ndarray:
    """Add film grain that changes on every frame. `size` is in pixels."""
    height, width = image.shape[:2]
    tile = _grain_tile(height, width, float(amount), max(1.0, float(size)))
    y, x = np.random.default_rng(frame).integers(0, 128, 2)
    return cv2.addWeighted(image, 1, tile[y:y + height, x:x + width], 1, -128)


def displace(
    image: np.ndarray, frame: int, amount: float = 0.02, scale: float = 0.25, speed: float = 0.01, seed: int = 0,
) -> np.ndarray:
    """Bend the picture with moving noise, for heat, water and energy.

    Args:
        scale: Size of one bump.
        speed: Drift per frame.
    """
    height, width = image.shape[:2]
    size, step = _short(image), 8
    span = max(height, width) / size
    cells = max(1, round(span / scale))
    # The noise is smooth, so a coarse grid of offsets is enough.
    rows, columns = ceil(height / step) + 1, ceil(width / step) + 1
    grid_y, grid_x = np.mgrid[0:rows, 0:columns].astype(np.float32) * (step / max(height, width) * _NOISE)
    drift = speed / span * _NOISE * frame

    def offsets(number: int, dx: float, dy: float) -> np.ndarray:
        tile = _smooth_noise(seed * 2 + number, cells)
        return cv2.remap(tile, (grid_x + dx) % _NOISE, (grid_y + dy) % _NOISE, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    # Two layers drifting apart boil instead of sliding.
    moves = [(offsets(n, drift, drift * 0.6) + offsets(n, -drift * 0.7 + 200, drift + 90)) * (amount * size)
             for n in (0, 1)]
    map_x, map_y = (cv2.resize(move, (columns * step, rows * step))[:height, :width] for move in moves)
    map_x += np.arange(width, dtype=np.float32)
    map_y += np.arange(height, dtype=np.float32)[:, None]
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=_EDGE)


def _fading(frame: int) -> float:
    """Fall from 1 toward 0 and start again every 24 frames, like a hit on each beat."""
    return exp(-0.15 * (frame % 24))


# The ClipFlow Live library plays these. Its list of effects is this table.
EXAMPLES = {
    "transform": lambda image, frame: transform(image, 1 + 0.3 * _fading(frame), 6 * _fading(frame)),
    "shake": lambda image, frame: shake(image, frame % 24, 0.05, decay=0.12),
    "blur": lambda image, frame: blur(image, 0.04 * _fading(frame)),
    "motion_blur": lambda image, frame: motion_blur(image, 0.25 * _fading(frame)),
    "radial_blur": lambda image, frame: radial_blur(image, 0.3 * _fading(frame)),
    "glow": lambda image, frame: glow(image, 0.4 + 1.2 * _fading(frame), 0.05, 0.4),
    "rgb_split": lambda image, frame: rgb_split(image, 0.03 * _fading(frame)),
    "grade": lambda image, frame: grade(image, 0.2, 1.3, 0.5, 0.6),
    "grain": lambda image, frame: grain(image, frame, 0.08),
    "displace": lambda image, frame: displace(image, frame, 0.04),
}
