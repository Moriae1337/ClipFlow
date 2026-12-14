"""Share six normalized RGB kernels without importing a timeline model."""

from typing import Optional

import numpy as np

from clipflow.rendering.bloom import Bloom
from clipflow.rendering.directional import offset as _offset
from clipflow.rendering.glow import Glow
from clipflow.rendering.sharpen import soften as _soften


def process_light(image: np.ndarray, kind: str, p: dict[str, float], tint: Optional[str]) -> np.ndarray:
    """Return an unmixed effect on straight encoded SDR RGB."""
    h, w = image.shape[:2]
    side = min(h, w)
    if kind == "flash":
        color = np.frombuffer(bytes.fromhex((tint or "#FFFFFF")[1:]), dtype=np.uint8)
        return np.broadcast_to(color.astype(np.float32) / 255, image.shape)
    if kind in ("bloom", "glow", "halation"):
        tint = tint or ("#FF541F" if kind == "halation" else "#FFFFFF")
        args = {**p, "tint": tint, "radius": 1}
        colors = image.reshape(-1, 3)
        if kind != "glow":
            emission = Bloom(**args).highlights(colors)
        else:
            args["hue"] %= 360
            emission = Glow(**args).emission(colors)
        halo = _soften(emission.reshape(image.shape).astype(np.float32), p["radius"] * side)
        if kind == "halation":
            # Suppress the hot core to leave a warm fringe along bright boundaries.
            halo = np.maximum(halo - emission.reshape(image.shape).astype(np.float32), 0)
        return image + (1 - image) * halo * p["intensity"]
    if kind == "vignette":
        x = (np.arange(w, dtype=np.float32) + 0.5) / w - p["center_x"]
        y = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h - p["center_y"]
        t = np.clip((2 * np.hypot(x, y) - p["radius"]) / p["feather"], 0, 1)
        return image * (1 - p["intensity"] * t * t * (3 - 2 * t))[..., None]
    if kind == "rgb_split":
        x, y = p["offset_x"] * w, p["offset_y"] * h
        return np.stack((_offset(image[..., 0], x, y), image[..., 1], _offset(image[..., 2], -x, -y)), axis=2)
    raise ValueError(f"Unknown light effect: {kind}")
