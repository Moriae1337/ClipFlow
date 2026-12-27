"""Read frame-indexed displacement fields and resample premultiplied layers."""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.warps import DisplacementSample, WaveSample
from clipflow.picture.rendering.raster.blend import LUMA
from clipflow.picture.rendering.raster.draw_fractal_noise import noise_field
from clipflow.picture.rendering.raster.fields import cached_field
from clipflow.picture.rendering.raster.matte import decode_map_frames


class MapReader:
    """Keep one current map per active stack and reuse it for holds and shutter samples."""

    def __init__(self):
        self._streams = {}
        self._used = set()

    def read(self, scope: int, op: DisplacementSample, frame: int) -> np.ndarray:
        assert op.asset_path is not None  # Noise displacement reads no map.
        key = (scope, op.asset_path, op.start_frame)
        self._used.add(key)
        position = 0 if Path(op.asset_path).suffix.lower() == ".png" else frame
        if key in self._streams and self._streams[key][1] > position:
            self._streams.pop(key)[0].close()
        if key not in self._streams:
            self._streams[key] = (decode_map_frames(op.asset_path, op.start_frame), -1, None)
        frames, last, rgba = self._streams[key]
        while last < position:
            decoded = next(frames, None)
            if decoded is None:
                raise ValueError("Displacement map is shorter than the requested effect window.")
            last += 1
            if last == position:
                rgba = decoded.to_ndarray(format="rgba")
        self._streams[key] = (frames, last, rgba)
        return rgba

    def finish_frame(self) -> None:
        """Release readers unused in this output frame."""
        for key in self._streams.keys() - self._used:
            self._streams.pop(key)[0].close()
        self._used.clear()

    def close(self) -> None:
        self._used.clear()
        self.finish_frame()


def _signal(rgba: np.ndarray, channel: str, width: int, height: int) -> np.ndarray:
    if channel == "luma":
        value = cv2.transform(rgba, np.array([[*LUMA, 0]], np.float32))
    else:
        value = rgba[..., {"red": 0, "green": 1, "blue": 2}[channel]]
    centered = value - 128
    field = centered / np.where(centered < 0, np.float32(128), np.float32(127))
    field *= rgba[..., 3] / 255
    if field.shape != (height, width):
        field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
    return field


def _wave_signal(wave: WaveSample, width: int, height: int) -> np.ndarray:
    """Return signed offsets, stabilizing discontinuities at half-cycle boundaries."""
    x = np.arange(width, dtype=np.float64) * wave.ux
    y = np.arange(height, dtype=np.float64) * wave.uy
    cycles = (x[None, :] + y[:, None]) / wave.wavelength_px - wave.phase
    t = np.round(cycles, 12) % 1
    if wave.shape == "sine":
        signal = np.sin(2 * np.pi * t)
    elif wave.shape == "triangle":
        signal = 1 - 4 * np.abs((t + 0.25) % 1 - 0.5)
    elif wave.shape == "square":
        signal = np.where(t < 0.5, 1, -1)
    else:
        signal = 2 * t - 1
    return signal.astype(np.float32)


def displace(layer: np.ndarray, op: DisplacementSample, rgba: Optional[np.ndarray]) -> np.ndarray:
    """Sample backward so positive uniform offsets move content right and down."""
    if not op.x_px and not op.y_px:
        return layer
    height, width = layer.shape[:2]
    if op.noise is not None or op.wave is not None:
        x, y = _generated_maps(op, width, height)
    else:
        if rgba is None:
            raise ValueError("Displacement requires map pixels.")
        rgba = rgba.astype(np.float32)
        dx = _signal(rgba, op.channel_x, width, height)
        dy = _signal(rgba, op.channel_y, width, height)
        x, y = _maps(op, width, height, dx, dy)
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(layer, x, y, cv2.INTER_LINEAR, borderMode=border[op.edge])


@cached_field
def _generated_maps(op: DisplacementSample, width: int, height: int):
    if op.wave is not None:
        dx = dy = _wave_signal(op.wave, width, height)
    else:
        assert op.noise is not None
        channels = {"red": 0, "luma": 0, "green": 1, "blue": 2}
        cx, cy = channels[op.channel_x], channels[op.channel_y]
        dx = noise_field(op.noise, width, height, channel=cx) * 2 - 1
        dy = dx if cx == cy else noise_field(op.noise, width, height, channel=cy) * 2 - 1
    return _maps(op, width, height, dx, dy)


def _maps(op, width, height, dx, dy):
    cols = np.arange(width, dtype=np.float32)
    rows = np.arange(height, dtype=np.float32)
    if op.pin_px > 0:
        left_right = np.minimum(cols, cols[::-1])
        top_bottom = np.minimum(rows, rows[::-1])
        t = np.minimum(1, np.minimum(left_right[None, :], top_bottom[:, None]) / op.pin_px)
        gain = t * t * (3 - 2 * t)
        dx, dy = dx * gain, dy * gain
    x = cols[None, :] - op.x_px * dx
    y = rows[:, None] - op.y_px * dy
    return x, y
