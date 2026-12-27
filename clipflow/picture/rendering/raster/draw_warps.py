"""Resample a premultiplied layer through geometric warps and editable meshes."""

from math import ceil, cos, floor, hypot, radians, sin, tan, tau

import cv2
import numpy as np

from clipflow.core.contracts.effects.warps import (
    BezierWarpSample,
    BulgeSample,
    CornerPinSample,
    MeshSample,
    MirrorSample,
    OpticsSample,
    Pair,
    PolarSample,
    RippleSample,
    TwirlSample,
)
from clipflow.picture.rendering.raster.fields import cached_field

_BORDERS = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}


def _axes(h: int, w: int, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Return broadcastable pixel coordinates without allocating full grids."""
    return np.arange(w, dtype=dtype)[None, :], np.arange(h, dtype=dtype)[:, None]


def _remap(image: np.ndarray, maps: tuple[np.ndarray, np.ndarray] | None, border: int) -> np.ndarray:
    """Keep the original image when the sampled warp misses the frame."""
    if maps is None:
        return image
    x, y = maps
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=border)


def bulge(image: np.ndarray, op: BulgeSample) -> np.ndarray:
    """Draw samples toward the pivot for positive strength and away for negative."""
    if not op.strength or not op.radius_px:
        return image
    maps = _bulge_maps(*image.shape[:2], op)
    return _remap(image, maps, _BORDERS[op.edge])


@cached_field
def _bulge_maps(h: int, w: int, op: BulgeSample):
    cols, rows = _axes(h, w)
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
    return _remap(image, maps, _BORDERS[op.edge])


@cached_field
def _twirl_maps(h: int, w: int, op: TwirlSample):
    cols, rows = _axes(h, w)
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
    return _remap(image, maps, _BORDERS[op.edge])


@cached_field
def _ripple_maps(h: int, w: int, op: RippleSample):
    cols, rows = _axes(h, w)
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
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    x, y = _axes(image.shape[0], image.shape[1], np.float64)
    distance = (x - op.x_px) * nx + (y - op.y_px) * ny
    # Ignore roundoff on the mirror line so those pixels stay bit-exact.
    shift = np.where(distance > 1e-9, 2 * distance, 0)
    mx = (x - shift * nx).astype(np.float32)
    my = (y - shift * ny).astype(np.float32)
    reflected = _remap(image, (mx, my), _BORDERS[op.edge])
    if op.amount == 1:
        return reflected
    return image + op.amount * (reflected - image)


def polar_coordinates(image: np.ndarray, op: PolarSample) -> np.ndarray:
    """Interpolate sampling coordinates, joining the two ends of the angular axis."""
    if not op.amount:
        return image
    maps = polar_coordinates_maps(*image.shape[:2], op)
    if op.mode == "wrap":
        # Wrap angular samples even when the radial edge is transparent.
        image = cv2.copyMakeBorder(image, 0, 0, 1, 1, cv2.BORDER_WRAP)
    return _remap(image, maps, _BORDERS[op.edge])


@cached_field
def polar_coordinates_maps(h: int, w: int, op: PolarSample):
    x, y = _axes(h, w, np.float64)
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
    cols, rows = _axes(h, w, np.float64)
    x, y = cols - op.x_px, rows - op.y_px
    r = np.hypot(x, y) / radius
    if op.mode == "fisheye":
        mapped = np.tan(theta * r) / scale
    else:
        mapped = np.arctan(scale * r) / theta
    gain = np.divide(mapped, r, out=np.ones_like(r), where=r > 0)
    mx = (op.x_px + x * gain).astype(np.float32)
    my = (op.y_px + y * gain).astype(np.float32)
    return _remap(image, (mx, my), _BORDERS[op.edge])


def corner_matrix(op: CornerPinSample, w: int, h: int) -> np.ndarray | None:
    """Map pixel boundaries to the destination quad, skipping identity pins."""
    source = ((-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5))
    if op.corners == source:
        return None
    return cv2.getPerspectiveTransform(np.array(source, np.float32), np.array(op.corners, np.float32))


def corner_pin(image: np.ndarray, op: CornerPinSample) -> np.ndarray:
    """Resample one homography and clip coverage to the four destination edges."""
    h, w = image.shape[:2]
    matrix = corner_matrix(op, w, h)
    if matrix is None:
        return image
    result = cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    result *= corner_coverage(op, w, h)[..., None]
    return result


@cached_field
def corner_coverage(op: CornerPinSample, w: int, h: int) -> np.ndarray:
    # Pixel-wide edge coverage prevents back-projection beyond the vanishing line.
    x, y = _axes(h, w)
    alpha = np.ones((h, w), np.float32)
    for i, (bx, by) in enumerate(op.corners):
        ax, ay = op.corners[i - 1]
        dx, dy = bx - ax, by - ay
        distance = ((y - ay) * dx - (x - ax) * dy) / hypot(dx, dy)
        np.minimum(alpha, distance + 0.5, out=alpha)
    return np.maximum(alpha, 0, out=alpha)


def _blend(a: Pair, b: Pair, t: np.ndarray, s: np.ndarray, k: int):
    p, q = a[0][k], a[1][k]
    r, z = b[0][k], b[1][k]
    if not (p or q or r or z):
        return 0.0
    return 3 * t * (1 - t) * ((1 - t) * (p + (r - p) * s) + t * (q + (z - q) * s))


def bezier_warp(image: np.ndarray, op: BezierWarpSample) -> np.ndarray:
    """Invert the bounded displacement field in strips and fade uncovered pixels."""
    if not any(x or y for pair in (op.top, op.bottom, op.left, op.right) for x, y in pair):
        return image
    maps = _bezier_warp_maps(*image.shape[:2], op)
    return _remap(image, maps, cv2.BORDER_CONSTANT)


@cached_field
def _bezier_warp_maps(h: int, w: int, op: BezierWarpSample):
    maps = np.empty((2, h, w), np.float32)
    x = (np.arange(w, dtype=np.float64)[None, :] + 0.5) / w
    for row in range(0, h, 128):
        stop = min(row + 128, h)
        y = (np.arange(row, stop, dtype=np.float64)[:, None] + 0.5) / h
        u, v = x, y
        for _ in range(96):
            a, b = np.clip(u, 0, 1), np.clip(v, 0, 1)
            nu = x - _blend(op.top, op.bottom, a, b, 0) - _blend(op.left, op.right, b, a, 0)
            nv = y - _blend(op.top, op.bottom, a, b, 1) - _blend(op.left, op.right, b, a, 1)
            delta = max(np.max(np.abs(nu - u)), np.max(np.abs(nv - v)))
            u, v = nu, nv
            if delta * max(h, w) < 0.0001:
                break
        else:
            raise ValueError("BГ©zier warp inverse did not converge.")
        mx, my = np.broadcast_arrays(u * w - 0.5, v * h - 0.5)
        maps[0, row:stop], maps[1, row:stop] = mx, my
    return maps


def _axis(t, count):
    z = np.clip(t, 0, count)
    i = np.minimum(z.astype(np.intp), count - 1)
    f = z - i
    return i, f * f * (3 - 2 * f), 6 * f * (1 - f)


def _component(grid, horizontal, vertical):
    i, a, da = horizontal
    j, b, db = vertical
    p = grid[j, i]
    h = grid[j, i + 1] - p
    k = grid[j + 1, i] - p
    cross = grid[j + 1, i + 1] - p - h - k
    return p + h * a + k * b + cross * a * b, (h + cross * b) * da, (k + cross * a) * db


def _inverse_strip(offsets, x, y, sx, sy):
    """Solve the forward map in grid units using its analytic Jacobian."""
    ny, nx = offsets.shape[1] - 1, offsets.shape[2] - 1
    u, v = np.broadcast_arrays(x, y)
    for _ in range(24):
        horizontal = _axis(u, nx)
        vertical = _axis(v, ny)

        dx, xx, xy = _component(offsets[0], horizontal, vertical)
        dy, yx, yy = _component(offsets[1], horizontal, vertical)
        rx, ry = u + dx - x, v + dy - y
        if max(np.max(np.abs(rx)) * sx, np.max(np.abs(ry)) * sy) < 1e-5:
            return u * sx - 0.5, v * sy - 0.5
        xx += 1
        yy += 1
        det = xx * yy - xy * yx
        du, dv = (yy * rx - xy * ry) / det, (xx * ry - yx * rx) / det
        # Limit jumps across cells when the local Jacobian is nearly singular.
        scale = np.maximum(1, 2 * np.maximum(np.abs(du), np.abs(dv)))
        u = np.clip(u - du / scale, 0, nx)
        v = np.clip(v - dv / scale, 0, ny)
    raise ValueError("Smooth mesh inversion did not converge. Reduce the node offsets.")


def smooth_mesh(image: np.ndarray, op: MeshSample) -> np.ndarray:
    """Interpolate offsets with zero normal derivative at each cell boundary."""
    maps = _smooth_mesh_maps(*image.shape[:2], op)
    return _remap(image, maps, cv2.BORDER_REPLICATE)


@cached_field
def _smooth_mesh_maps(h: int, w: int, op: MeshSample):
    nodes = np.asarray(op.nodes, np.float64)
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    sx, sy = w / nx, h / ny
    offsets = np.stack(
        (nodes[..., 0] * nx - np.arange(nx + 1), nodes[..., 1] * ny - np.arange(ny + 1)[:, None])
    )
    maps = np.empty((2, h, w), np.float32)
    x = (np.arange(w)[None, :] + 0.5) / sx
    for row in range(0, h, 96):
        stop = min(row + 96, h)
        y = (np.arange(row, stop)[:, None] + 0.5) / sy
        mx, my = _inverse_strip(offsets, x, y, sx, sy)
        maps[0, row:stop], maps[1, row:stop] = mx, my
    return maps


def _inverse(x, y, b, c, d):
    """Solve p = b*u + c*v + d*u*v for the positive-Jacobian root."""
    a = b[0] * d[1] - b[1] * d[0]
    k = b[0] * c[1] - b[1] * c[0] - x * d[1] + y * d[0]
    f = x * c[1] - y * c[0]
    disc = k * k + 4 * a * f
    root = np.sqrt(np.maximum(0, disc))
    # Rationalize the root when subtracting two nearly equal values.
    u = np.divide(2 * f, k + root, out=np.zeros_like(root), where=k + root != 0)
    if a:
        u = np.where(k < 0, (root - k) / (2 * a), u)
    cx, cy = c[0] + d[0] * u, c[1] + d[1] * u
    norm = cx * cx + cy * cy
    v = np.divide((x - b[0] * u) * cx + (y - b[1] * u) * cy, norm, out=np.zeros_like(u), where=norm > 0)
    valid = (
        (k + 2 * a * u > 0)
        & (disc > 0)
        & (norm > 0)
        & (u >= -1e-9)
        & (u <= 1 + 1e-9)
        & (v >= -1e-9)
        & (v <= 1 + 1e-9)
    )
    return u, v, valid


def mesh_warp(image: np.ndarray, op: MeshSample) -> np.ndarray:
    """Sample normalized destinations at pixel centers with a fixed outer boundary."""
    if op.identity:
        return image
    if op.interpolation == "smooth":
        return smooth_mesh(image, op)
    maps = _mesh_warp_maps(*image.shape[:2], op)
    return _remap(image, maps, cv2.BORDER_REPLICATE)


@cached_field
def _mesh_warp_maps(h: int, w: int, op: MeshSample):
    nodes = np.asarray(op.nodes, np.float64)
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    mx = np.full((h, w), np.nan, np.float32)
    my = np.empty_like(mx)
    for j in range(ny):
        for i in range(nx):
            quad = nodes[j : j + 2, i : i + 2]
            a = quad[0, 0]
            b, c = quad[0, 1] - a, quad[1, 0] - a
            d = quad[1, 1] - a - b - c
            x0, y0 = quad.min(axis=(0, 1)) * (w, h)
            x1, y1 = quad.max(axis=(0, 1)) * (w, h)
            left, right = floor(x0), ceil(x1)
            x = (np.arange(left, right)[None, :] + 0.5) / w - a[0]
            for row in range(floor(y0), ceil(y1), 128):
                stop = min(row + 128, ceil(y1))
                y = (np.arange(row, stop)[:, None] + 0.5) / h - a[1]
                u, v, valid = _inverse(x, y, b, c, d)
                mx[row:stop, left:right][valid] = (i + u[valid]) * (w / nx) - 0.5
                my[row:stop, left:right][valid] = (j + v[valid]) * (h / ny) - 0.5
    if np.isnan(mx).any():
        raise ValueError("Mesh inversion left uncovered pixels.")
    return mx, my
