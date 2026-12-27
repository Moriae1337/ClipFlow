"""Average or sharpen samples of float RGB and premultiplied layers."""

from collections.abc import Iterator
from math import ceil, cos, hypot, pi, radians, sin

import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import AberrationSample
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, straight_rgb
from clipflow.picture.rendering.raster.rows import by_rows


def offset(channel: np.ndarray, x: float, y: float) -> np.ndarray:
    """Translate one or more channels by a pixel offset with reflected edges."""
    h, w = channel.shape[:2]
    return cv2.warpAffine(channel, np.array([[1, 0, x], [0, 1, y]], np.float32), (w, h), borderMode=cv2.BORDER_REFLECT_101)


def directional_blur(image: np.ndarray, length: float, angle_deg: float) -> np.ndarray:
    """Average 13 offsets along a line measured in short sides, clockwise from +x."""
    if not length:
        return image
    side = min(image.shape[:2])
    theta = np.deg2rad(angle_deg)
    width, samples = image.shape[1], 13
    across, down = np.cos(theta) * length * side, np.sin(theta) * length * side
    if min(abs(across), abs(down)) < 0.01 and max(abs(across), abs(down)) < 40:
        return _straight_blur(image, across if abs(across) > abs(down) else down, abs(across) > abs(down), samples)
    shifts = [np.array([np.cos(theta) * t * length * side, np.sin(theta) * t * length * side], np.float32)
              for t in np.linspace(-.5, .5, samples)]
    result = np.empty_like(image)

    def average(rows):
        total = np.zeros_like(image[rows])
        for x, y in shifts:
            # Sample the whole picture but write only this band, shifted up to its first row.
            matrix = np.array([[1, 0, float(x)], [0, 1, float(y) - rows.start]])
            total += cv2.warpAffine(image, matrix, (width, len(total)), borderMode=cv2.BORDER_REFLECT_101)
        result[rows] = total / samples

    by_rows(average, len(image))
    return result


def _straight_blur(image: np.ndarray, reach: float, horizontal: bool, samples: int) -> np.ndarray:
    """Average the same offsets with one short kernel when the line follows rows or columns."""
    radius = int(abs(reach) / 2) + 1
    kernel = np.zeros(2 * radius + 1, np.float32)
    for shift in np.linspace(-.5, .5, samples) * reach:
        base = int(np.floor(shift))
        kernel[radius + base] += 1 - (shift - base)
        if shift > base:
            kernel[radius + base + 1] += shift - base
    kernel /= samples
    one = np.ones(1, np.float32)
    if not horizontal:
        image = cv2.copyMakeBorder(image, radius, radius, 0, 0, cv2.BORDER_REFLECT_101)
    height = len(image) - (0 if horizontal else 2 * radius)
    result = np.empty((height, *image.shape[1:]), image.dtype)

    def average(rows):
        if horizontal:
            result[rows] = cv2.sepFilter2D(image[rows], -1, kernel, one, borderType=cv2.BORDER_REFLECT_101)
        else:
            band = image[rows.start:rows.stop + 2 * radius]
            result[rows] = cv2.sepFilter2D(band, -1, one, kernel)[radius:-radius]

    by_rows(average, height)
    return result


def _axis(image: np.ndarray, radius: float, horizontal: bool) -> np.ndarray:
    """Give the two outermost texels fractional coverage between integer radii."""
    if radius == 0:
        return image
    whole = int(radius)
    size = 2 * whole + 1
    kernel = (size, 1) if horizontal else (1, size)
    inner = cv2.blur(image, kernel, borderType=cv2.BORDER_REFLECT_101) if whole else image
    fraction = radius - whole
    if not fraction:
        return inner
    larger = (size + 2, 1) if horizontal else (1, size + 2)
    outer = cv2.blur(image, larger, borderType=cv2.BORDER_REFLECT_101)
    # Compensate for the different normalization of the two box averages.
    weight = fraction * (size + 2) / (size + 2 * fraction)
    return cv2.addWeighted(inner, 1 - weight, outer, weight, 0)


COMPOUND_LEVELS = (0, 1/32, 1/16, 1/8, 1/4, 3/8, 1/2, 3/4, 1)


def box_blur(image: np.ndarray, radius_x_px: float, radius_y_px: float, passes: int) -> np.ndarray:
    """Average premultiplied channels over each axis for the requested passes."""
    for _ in range(passes):
        image = _axis(image, radius_x_px, True)
        image = _axis(image, radius_y_px, False)
    return image


def aperture(radius: float, blades: int, rotation_deg: float) -> np.ndarray:
    """Approximate pixel coverage with a one-pixel ramp at the aperture boundary."""
    extent = ceil(radius)
    x = np.arange(-extent, extent + 1, dtype=np.float64)[None, :]
    y = x.T
    if blades:
        # Edge normals lie halfway between successive vertices.
        distance = np.full((x.size, x.size), np.inf)
        apothem = radius * cos(pi / blades)
        for i in range(blades):
            angle = radians(rotation_deg % 360) + (2 * i + 1) * pi / blades
            np.minimum(distance, apothem - x * cos(angle) - y * sin(angle), out=distance)
    else:
        distance = radius - np.hypot(x, y)
    weights = np.clip(distance + 0.5, 0, 1)
    return (weights / weights.sum()).astype(np.float32)


def camera_lens_blur(image: np.ndarray, radius_px: float, blades: int, rotation_deg: float) -> np.ndarray:
    """Spread each pixel over a disk or polygon with clockwise vertex rotation."""
    if not radius_px:
        return image
    kernel = aperture(radius_px, blades, rotation_deg)
    # OpenCV correlates. Reverse the kernel to preserve odd-sided aperture orientation.
    out = cv2.filter2D(image, -1, kernel[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101)
    if out.shape[2] == 4:
        np.clip(out[..., 3], 0, 1, out=out[..., 3])
    return out


def spin_blur(image: np.ndarray, angle_deg: float, center_x: float, center_y: float) -> np.ndarray:
    """Blur symmetrically over a full arc in degrees about a normalized canvas point."""
    if not angle_deg:
        return image
    h, w = image.shape[:2]
    total = image.copy()
    scratch = np.empty_like(image, order="C")
    count = 1
    for matrix in spin_matrices(w, h, angle_deg, center_x, center_y):
        cv2.warpAffine(image, matrix, (w, h), dst=scratch, borderMode=cv2.BORDER_REFLECT_101)
        total += scratch
        count += 1
    total /= count
    return total


def spin_matrices(w: int, h: int, angle_deg: float, center_x: float, center_y: float) -> Iterator[np.ndarray]:
    """Yield the same pairs of shutter poses for OpenCV and OpenCL."""
    x, y = center_x * w - 0.5, center_y * h - 0.5
    radius = hypot(max(x, w - 1 - x), max(y, h - 1 - y))
    # Aim for one pixel per step at the furthest corner. Bound work on long arcs.
    half = min(64, max(1, ceil(radius * radians(angle_deg) / 2)))
    for i in range(1, half + 1):
        angle = angle_deg * i / (2 * half)
        for rotation in (-angle, angle):
            yield cv2.getRotationMatrix2D((x, y), rotation, 1.0)


def zoom_blur(image: np.ndarray, amount: float, center_x: float, center_y: float) -> np.ndarray:
    """Average 13 scales from 1 to 1 + amount around normalized canvas coordinates."""
    if not amount:
        return image
    h, w = image.shape[:2]
    center = (center_x * w - .5, center_y * h - .5)
    total = np.zeros_like(image)
    samples = 13
    for t in np.linspace(-.5, .5, samples):
        matrix = cv2.getRotationMatrix2D(center, 0, 1 + amount * (t + .5))
        total += cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return total / samples


def reduced_size(w: int, h: int, sigma: float) -> tuple[int, int]:
    """Scale broad halos to a working sigma of about 12 pixels on either backend."""
    return max(1, round(w * 12 / sigma)), max(1, round(h * 12 / sigma))


def soften(image: np.ndarray, sigma: float) -> np.ndarray:
    """Blur float channels using a reduced working size for broad kernels."""
    if sigma < .1:
        return image
    # Keep broad halos affordable on high resolution footage.
    h, w = image.shape[:2]
    if sigma > 12:
        size = reduced_size(w, h, sigma)
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(small, (0, 0), sigma * size[0] / w, sigmaY=sigma * size[1] / h)
        return cv2.resize(soft, (w, h))
    return cv2.GaussianBlur(image, (0, 0), sigma)


def sharpen(image: np.ndarray, radius: float, amount: float) -> np.ndarray:
    """Enhance detail in RGB or premultiplied four-channel data without clipping.

    Radius is Gaussian sigma in short-side fractions. The caller controls output range.
    """
    sigma = radius * min(image.shape[:2])
    if not amount or sigma < 0.1:
        return image
    soft = soften(image, sigma)
    if image.shape[2] == 3:
        return image + (image - soft) * amount

    # Normalize by blurred coverage so a mask edge alone creates no detail.
    color, alpha = image[..., :3], image[..., 3:]
    coverage = soft[..., 3:]
    reference = soft[..., :3]
    np.divide(reference, coverage, out=reference, where=coverage > 0)
    reference *= alpha
    out = image.copy()
    out[..., :3] += (color - reference) * amount
    return out


def chromatic_aberration(layer: np.ndarray, op: AberrationSample, space: BlendSpace) -> np.ndarray:
    """Sample premultiplied red and blue with reflected borders and alpha normalization."""
    if not op.amount:
        return layer
    h, w = layer.shape[:2]
    alpha = layer[..., 3]
    rgb = straight_rgb(layer, space)
    for channel, offset in ((0, op.amount), (2, -op.amount)):
        matrix = np.array([[1 - offset, 0, offset * op.x_px], [0, 1 - offset, offset * op.y_px]])
        pair = np.stack((rgb[..., channel] * alpha, alpha), axis=-1)
        warped = cv2.warpAffine(
            pair,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Keep the local channel where the displaced sample has no coverage.
        np.divide(warped[..., 0], warped[..., 1], out=rgb[..., channel], where=warped[..., 1] > 0)
    result = layer.copy()
    result[..., :3] = encode_rgb(rgb, space) * alpha[..., None]
    return result
