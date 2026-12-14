"""Build stylized flare components in encoded SDR without adding coverage."""

import numpy as np

from clipflow.contracts.lens_flare import FlareSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb


def _profile(distance: np.ndarray) -> np.ndarray:
    """Fade smoothly from one at zero to zero at unit distance."""
    t = np.maximum(1 - np.abs(distance), 0)
    return t * t * (3 - 2 * t)


def lens_flare(layer: np.ndarray, op: FlareSample, space: BlendSpace) -> np.ndarray:
    """Screen a core, annular halo, reflected ghost and horizontal streak."""
    if not op.intensity or not op.radius_px or op.tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    dx, dy = x - op.x_px, y - op.y_px
    radius = max(op.radius_px, 1e-6)
    gain = np.zeros((h, w), dtype=np.float32)
    if op.core or op.halo:
        r = np.hypot(dx, dy) / radius
        if op.core:
            gain += op.core * (_profile(r * 6) + 0.5 * _profile(r))
        if op.halo:
            gain += op.halo * _profile((r - 1) * 7)
    if op.ghost:
        cx, cy = (w - 1) / 2, (h - 1) / 2
        gx = cx + (cx - op.x_px) * op.ghost_distance
        gy = cy + (cy - op.y_px) * op.ghost_distance
        d = np.hypot(x - gx, y - gy) / radius
        gain += op.ghost * (0.5 * _profile(d * 1.6) + _profile((d - 0.47) * 14))
    if op.streak and op.length_px:
        gain += op.streak * _profile(dx / max(op.length_px, 1e-6)) * _profile(dy / max(0.5, radius * 0.065))
    active = (gain > 0) & (layer[..., 3] > 0)
    if not active.any():
        return layer
    pixels = layer[active]
    rgb = _rgb(pixels, space)
    tint = np.frombuffer(bytes.fromhex(op.tint[1:]), dtype=np.uint8).astype(np.float32) / 255
    light = -np.expm1(-gain[active, None] * op.intensity * tint)
    out = layer.copy()
    out[active, :3] = _encode(rgb + (1 - rgb) * light, space) * pixels[:, 3:]
    return out
