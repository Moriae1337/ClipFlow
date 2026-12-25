"""Sample synthetic plates for visual retrieval without reading workspace footage."""

import hashlib

import cv2 as cv
import numpy as np

from clipflow.picture.effects.effect_recipes import visual_recipe
from clipflow.picture.effects.preview import compare, example, plate
from clipflow.picture.rendering.compositor import composite_frame

W, H, N = 128, 72, 12
SCENES = ("motion", "grid", "lights")
VECTOR_SIZE = len(SCENES) * N * (8 * 4 * 4 * 2 + 4 * 2 * 4)


def picture(scene, side, t):
    """Generate two synchronized, deterministic inputs per scene."""
    if scene == "motion":
        return cv.resize(plate(side, t), (W, H), interpolation=cv.INTER_AREA)
    y, x = np.indices((H, W), dtype=np.float32)
    if scene == "grid":
        u = (x + 3 * t) % 16
        v = (y - 2 * t) % 12
        im = np.stack([x / W, y / H, (x + y) / (W + H)], axis=-1)
        im[(u < 1) | (v < 1)] = 1
        im[(u >= 8) & (v >= 6)] *= 0.22
        if side:
            im = 1 - im[:, ::-1, ::-1]
    else:
        im = np.full((H, W, 3), [0.025, 0.04, 0.09], np.float32)
        for j in range(5):
            cx, cy = (j * 29 + 5 * t + side * 40) % W, (j * 23 + 3 * t) % H
            glow = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (10 + 28 * j))
            im += glow[..., None] * np.float32([1.5, 0.72, 0.24] if (j + side) % 2 else [0.45, 0.87, 1.3])
        im = np.minimum(im, 1)
    return np.dstack((im, np.ones((H, W), np.float32))).astype("f")


def plates(n):
    """Return `n` synthetic frames for both sides of a cut in every test scene."""
    return [
        [[picture(scene, side, round(i * (N - 1) / max(1, n - 1))) for i in range(n)] for side in (0, 1)]
        for scene in SCENES
    ]


def settings(card, n):
    """Return example settings of an effect and its expanded recipe."""
    if card.route == "blend":
        return dict(opacity=0.65), {}
    config = example(card, n)
    return config, visual_recipe(**config) if card.revision else {}


def render(card, config, body, a, b):
    """Yield original and treated frames of one effect across a cut."""
    if card.route == "blend":
        for x, y in zip(a, b):
            yield x, composite_frame([x, y * config["opacity"]], blend_mode=card.title)
    else:
        cut = len(a) // 2
        source = a[:cut] + b[cut:]
        for _, original, treated in compare(config, body, len(a), source, cut=cut):
            yield original, treated


def unit(v):
    """Normalize without assigning a direction to a zero signal."""
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > 0)


def fingerprint(sequences):
    """Pool signed and absolute RGBA changes over space and normalized time."""
    digest = hashlib.sha256()
    features = []
    edges = []
    for pairs in sequences:
        rows = []
        edge_rows = []
        for clean, out in pairs:
            if clean.shape != out.shape or out.shape != (H, W, 4) or not np.isfinite(out).all():
                raise ValueError("Invalid VFX fingerprint sample.")
            clipped = out.clip(0, 1)
            digest.update(np.rint(clipped * 255).astype("uint8").tobytes())
            delta = clipped - clean
            rows.append(
                np.stack(
                    [cv.resize(part, (8, 4), interpolation=cv.INTER_AREA) for part in (delta, np.abs(delta))]
                )
            )
            luminance = [cv.cvtColor(img, cv.COLOR_RGBA2GRAY) for img in (clean, clipped)]
            detail = []
            for dx, dy in ((1, 0), (0, 1)):
                x, y = [cv.Sobel(gray, cv.CV_32F, dx, dy, ksize=3) for gray in luminance]
                for diff in (np.abs(y) - np.abs(x), np.abs(y - x)):
                    detail.append(cv.resize(diff, (4, 2), interpolation=cv.INTER_AREA))
            edge_rows.append(detail)
        for data, target in ((rows, features), (edge_rows, edges)):
            block = np.asarray(data, dtype="<f4").reshape(len(data), -1)
            target.append(cv.resize(block, (block.shape[1], N), interpolation=cv.INTER_LINEAR))
    base = np.stack(features).ravel()
    edge = np.stack(edges).ravel()
    norm = float(np.linalg.norm(base))
    vector = np.concatenate([unit(base), unit(edge)])
    return unit(vector), digest.hexdigest(), norm


def unseen(n):
    """Create a fourth target with diagonal edges, gradients and moving fine texture."""
    y, x = np.indices((H, W), dtype=np.float32)

    def frame(side, t):
        u = x + 0.37 * y + 3 * t
        v = y - 0.19 * x + 2 * t
        a = np.sin(u / (0.9 + side)) * np.cos(v / 3)
        b = np.cos((x - W * 0.55) ** 2 / 75 + (y - H * 0.4) ** 2 / 35 + t + 2 * side)
        c = np.where((u + side * 31) % 64 < 28, 0.96, 0.02)
        image = np.stack([0.5 + 0.48 * a, 0.5 + 0.49 * b, c, np.ones_like(x)], axis=-1).astype("f")
        return np.ascontiguousarray(image[:, ::-1]) if side else image

    return [[frame(side, i) for i in range(n)] for side in (0, 1)]


def pixels(pairs):
    """Stack treated frames as 8-bit pixels."""
    return np.stack([np.rint(dst.clip(0, 1) * 255).astype("uint8") for _, dst in pairs])
