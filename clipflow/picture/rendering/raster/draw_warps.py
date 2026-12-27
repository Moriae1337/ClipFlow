"""Resample a premultiplied layer through closed-form spatial deformations."""

from math import cos, hypot, radians, sin, tan, tau

import cv2
import numpy as np

from clipflow.core.contracts.effects.warps import (
    BulgeSample,
    CornerPinSample,
    MirrorSample,
    OpticsSample,
    PolarSample,
    RippleSample,
    TwirlSample,
)
from clipflow.picture.rendering.raster.fields import cached_field

_BORDERS = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}


def bulge(image: np.ndarray, op: BulgeSample) -> np.ndarray:
    """Draw samples toward the pivot for positive strength and away for negative."""
    if not op.strength or not op.radius_px:
        return image
    maps = _bulge_maps(*image.shape[:2], op)
    if maps is None:
        return image
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])


@cached_field
def _bulge_maps(h: int, w: int, op: BulgeSample):
    cols = np.arange(w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None]
    x, y = cols - op.x_px, rows - op.y_px
    r2 = x * x + y * y
    limit = op.radius_px**2
    inside = r2 < limit
    if not inside.any():
        return None
    # The squared envelope has zero slope at the rim. The strength cap keeps radii ordered.
    gain = np.zeros_like(r2)
    gain[inside] = op.strength * (1 - r2[inside] / limit) ** 2
    return cols - x * gain, rows - y * gain


def twirl(image: np.ndarray, op: TwirlSample) -> np.ndarray:
    """Sample the inverse rotation to move content clockwise for positive angles."""
    if not op.angle_deg or not op.radius_px:
        return image
    maps = _twirl_maps(*image.shape[:2], op)
    if maps is None:
        return image
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])


@cached_field
def _twirl_maps(h: int, w: int, op: TwirlSample):
    cols = np.arange(w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None]
    x, y = cols - op.x_px, rows - op.y_px
    distance = np.hypot(x, y)
    inside = distance < op.radius_px
    if not inside.any():
        return None
    theta = np.zeros_like(distance)
    theta[inside] = radians(op.angle_deg) * (1 - distance[inside] / op.radius_px) ** op.falloff
    c, s = np.cos(theta), np.sin(theta)
    source_x = op.x_px + c * x + s * y
    source_y = op.y_px - s * x + c * y
    return source_x, source_y


def ripple(image: np.ndarray, op: RippleSample) -> np.ndarray:
    """Sample along radial rays with a smooth taper at the pivot and outer rim."""
    if not op.amplitude_px or not op.radius_px:
        return image
    maps = _ripple_maps(*image.shape[:2], op)
    if maps is None:
        return image
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])


@cached_field
def _ripple_maps(h: int, w: int, op: RippleSample):
    cols = np.arange(w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None]
    x, y = cols - op.x_px, rows - op.y_px
    distance = np.hypot(x, y)
    inside = (distance > 0) & (distance < op.radius_px)
    if not inside.any():
        return None
    r = distance[inside]
    fade = min(op.radius_px * 0.5, op.wavelength_px * 0.5)
    t = np.minimum(1, np.minimum(r, op.radius_px - r) / fade)
    envelope = t * t * (3 - 2 * t)
    wave = np.sin(tau * (r / op.wavelength_px - op.phase))
    gain = np.zeros_like(distance)
    gain[inside] = op.amplitude_px * envelope * wave / r
    return cols - x * gain, rows - y * gain


def mirror(image: np.ndarray, op: MirrorSample) -> np.ndarray:
    """Copy the negative side of a directed normal onto its positive side."""
    if not op.amount:
        return image
    h, w = image.shape[:2]
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    x = np.arange(w, dtype=np.float64)[None, :]
    y = np.arange(h, dtype=np.float64)[:, None]
    distance = (x - op.x_px) * nx + (y - op.y_px) * ny
    # Ignore roundoff on the mirror line so those pixels stay bit-exact.
    shift = np.where(distance > 1e-9, 2 * distance, 0)
    mx = (x - shift * nx).astype(np.float32)
    my = (y - shift * ny).astype(np.float32)
    reflected = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])
    if op.amount == 1:
        return reflected
    return image + op.amount * (reflected - image)


def polar_coordinates(image: np.ndarray, op: PolarSample) -> np.ndarray:
    """Interpolate sampling coordinates, joining the two ends of the angular axis."""
    if not op.amount:
        return image
    maps = _polar_coordinates_maps(*image.shape[:2], op)
    if op.mode == "wrap":
        # Wrap angular samples even when the radial edge is transparent.
        image = cv2.copyMakeBorder(image, 0, 0, 1, 1, cv2.BORDER_WRAP)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])


@cached_field
def _polar_coordinates_maps(h: int, w: int, op: PolarSample):
    x = np.arange(w, dtype=np.float64)[None, :]
    y = np.arange(h, dtype=np.float64)[:, None]
    if op.mode == "wrap":
        dx, dy = x - op.x_px, y - op.y_px
        r = np.hypot(dx, dy)
        angle = (np.arctan2(dx, -dy) / tau - op.rotation) % 1
        # The pole has no unique longitude. Anchor it to the first column.
        mx = np.where(r == 0, 0, angle * w - 0.5)
        my = np.maximum(0, r * (h / op.radius_px) - 0.5)
        mx = x + op.amount * (mx - x) + 1
        my = y + op.amount * (my - y)
    else:
        theta = tau * ((x + 0.5) / w + op.rotation)
        r = (y + 0.5) * (op.radius_px / h)
        mx = x + op.amount * (op.x_px + r * np.sin(theta) - x)
        my = y + op.amount * (op.y_px - r * np.cos(theta) - y)
    return mx.astype(np.float32), my.astype(np.float32)


def optics_compensation(image: np.ndarray, op: OpticsSample) -> np.ndarray:
    """Resample premultiplied pixels with radius normalized to the farthest corner."""
    h, w = image.shape[:2]
    radius = hypot(max(op.x_px, w - 1 - op.x_px), max(op.y_px, h - 1 - op.y_px))
    theta = radians(op.fov_deg) * 0.5
    if not radius or theta < 1e-8:
        return image
    scale = theta + op.compensation * (tan(theta) - theta)
    x = np.arange(w, dtype=np.float64)[None, :] - op.x_px
    y = np.arange(h, dtype=np.float64)[:, None] - op.y_px
    r = np.hypot(x, y) / radius
    if op.mode == "fisheye":
        mapped = np.tan(theta * r) / scale
    else:
        mapped = np.arctan(scale * r) / theta
    gain = np.divide(mapped, r, out=np.ones_like(r), where=r > 0)
    mx = (op.x_px + x * gain).astype(np.float32)
    my = (op.y_px + y * gain).astype(np.float32)
    return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=_BORDERS[op.edge])


def corner_pin(image: np.ndarray, op: CornerPinSample) -> np.ndarray:
    """Resample one homography and clip coverage to the four destination edges."""
    h, w = image.shape[:2]
    source = ((-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5))
    if op.corners == source:
        return image
    matrix = cv2.getPerspectiveTransform(np.array(source, np.float32), np.array(op.corners, np.float32))
    result = cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    result *= _corner_coverage(op, w, h)[..., None]
    return result


@cached_field
def _corner_coverage(op: CornerPinSample, w: int, h: int) -> np.ndarray:
    # Pixel-wide edge coverage prevents back-projection beyond the vanishing line.
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    alpha = np.ones((h, w), np.float32)
    for i, (bx, by) in enumerate(op.corners):
        ax, ay = op.corners[i - 1]
        dx, dy = bx - ax, by - ay
        distance = ((y - ay) * dx - (x - ax) * dy) / hypot(dx, dy)
        np.minimum(alpha, distance + 0.5, out=alpha)
    return np.maximum(alpha, 0, out=alpha)
