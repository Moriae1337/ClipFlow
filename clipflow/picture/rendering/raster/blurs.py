"""Average samples of float RGB and premultiplied layers."""


import cv2
import numpy as np

from clipflow.core.contracts.effects.blur import AberrationSample
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, straight_rgb
from clipflow.picture.rendering.raster.rows import by_rows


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
