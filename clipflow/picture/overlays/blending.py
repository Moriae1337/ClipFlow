"""Time an overlay, stream its frames and blend them into a picture."""

import subprocess
from collections.abc import Callable, Generator, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from fractions import Fraction
from functools import lru_cache
from itertools import islice
from math import ceil
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, Optional

import av
import numpy as np
from PIL import Image

from clipflow.core import processes
from clipflow.picture.rendering.stream_info import probe_stream

BlendMode = Literal[
    "normal", "screen", "add", "multiply", "overlay", "soft_light", "difference", "lighten", "darken"
]
Change = Callable[[np.ndarray, int], np.ndarray]


# Blending premultiplied RGBA layers.

def _blend(base: np.ndarray, top: np.ndarray, mode: BlendMode) -> np.ndarray:
    if mode == "screen":
        return base + top - base * top
    if mode == "add":
        return np.minimum(base + top, 1)
    if mode == "multiply":
        return base * top
    if mode == "overlay":
        return np.where(base <= 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    if mode == "soft_light":
        d = np.where(base <= 0.25, ((16 * base - 12) * base + 4) * base, np.sqrt(base))
        return np.where(
            top <= 0.5,
            base - (1 - 2 * top) * base * (1 - base),
            base + (2 * top - 1) * (d - base),
        )
    if mode == "difference":
        return np.abs(base - top)
    if mode == "lighten":
        return np.maximum(base, top)
    if mode == "darken":
        return np.minimum(base, top)
    raise ValueError(f"Unsupported blend mode: {mode}")


def _straight(layer: np.ndarray) -> np.ndarray:
    """Return straight RGB clipped to the unit range."""
    alpha = layer[..., 3:]
    if np.all(alpha == 1):
        color = layer[..., :3].copy()
    else:
        color = np.divide(layer[..., :3], alpha, out=np.zeros_like(layer[..., :3]), where=alpha > 0)
    return np.clip(color, 0, 1, out=color)


def _blended(backdrop: np.ndarray, source: np.ndarray, mode: BlendMode) -> np.ndarray:
    """Replace only the overlap contribution before standard source-over compositing."""
    result = source.copy()
    # Short bands stay in the CPU cache.
    for start in range(0, source.shape[0], 24):
        rows = slice(start, start + 24)
        base, top = backdrop[rows], source[rows]
        if not base[..., 3].any() or not top[..., 3].any():
            continue
        # Transparent columns cannot affect a premultiplied overlay.
        columns = slice(None)
        if not top[:, 0, 3].any() or not top[:, -1, 3].any():
            active = np.flatnonzero(top[..., 3].any(axis=0))
            columns = slice(active[0], active[-1] + 1)
            base, top = base[:, columns], top[:, columns]
        target = _blend(_straight(base), _straight(top), mode) * top[..., 3:]
        result[rows, columns, :3] += (target - top[..., :3]) * base[..., 3:]
    return result


def merge_layer(output: np.ndarray, layer: np.ndarray, *, blend_mode: BlendMode = "normal") -> None:
    """Merge a premultiplied layer into `output` in place. The two must not share storage."""
    if blend_mode != "normal":
        layer = _blended(output, layer, blend_mode)
    # Filtered layers can exceed unit alpha by a rounding error.
    output *= 1 - np.minimum(layer[..., 3:], 1)
    output += layer
    np.minimum(output[..., 3], 1, out=output[..., 3])


# Choosing where the overlay starts.

def _samples(container: av.container.InputContainer, stream: av.VideoStream,
             duration: float) -> Iterator[av.VideoFrame]:
    """Decode short bursts exactly and sample long sources across their timeline."""
    if duration * float(stream.average_rate or 30) <= 240:
        yield from islice(container.decode(stream), 240)
        return
    origin = stream.start_time or 0
    for target in np.linspace(0, duration, 48, endpoint=False):
        tick = origin + int(target / float(stream.time_base or 1))
        container.seek(tick, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is not None and frame.pts >= tick:
                yield frame
                break


@lru_cache(maxsize=128)
def _profile(path: Path, size: int, modified: int, mode: BlendMode) -> tuple[float, float]:
    """Return the time of the strongest sample and the duration in seconds.

    `size` and `modified` only make a changed file miss the cache.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if not stream.duration or not stream.time_base:
            return 0.0, 0.0
        duration = float(stream.duration * stream.time_base)
        scores = []
        for frame in _samples(container, stream, duration):
            if frame.pts is None:
                continue
            time = float((frame.pts - (stream.start_time or 0)) * stream.time_base)
            image = frame.reformat(width=160, height=90, format="rgba", interpolation="AREA")
            rgba = image.to_ndarray().astype(np.float32) / 255
            strength = rgba[..., 3]
            if mode != "normal":
                light = rgba[..., :3].mean(axis=2)
                if mode in ("multiply", "darken"):
                    light = 1 - light
                elif mode in ("overlay", "soft_light"):
                    light = abs(light - 0.5)
                strength = strength * light
            scores.append((time, float(strength.mean())))
        if not scores:
            return 0.0, duration
        peak, high = max(scores, key=lambda pair: pair[1])
        if high - min(score for _, score in scores) < 1e-5:
            return 0.0, duration
        return peak, duration


def source_offset(path: Path, mode: BlendMode, rate: Fraction, frames: int, target: int) -> float:
    """Return the start in source seconds that puts the strongest sample on output frame `target`.

    The window of `frames` stays inside the overlay.
    """
    if path.suffix.lower() == ".png":
        return 0.0
    stat = path.stat()
    try:
        peak, duration = _profile(path, stat.st_size, stat.st_mtime_ns, mode)
    except (av.error.FFmpegError, IndexError):
        return 0.0
    return max(0.0, min(peak - float(target / rate), duration - float(frames / rate)))


# Reading the overlay.

def _fit(width: int, height: int, width_out: int, height_out: int, still: bool) -> tuple[int, int]:
    scale = min(width_out / width, height_out / height)
    if still:
        scale = min(scale, 1)
    return max(1, round(width * scale)), max(1, round(height * scale))


def _canvas(pixels: np.ndarray, width_out: int, height_out: int) -> np.ndarray:
    """Center straight source pixels on a transparent premultiplied canvas."""
    height, width = pixels.shape[:2]
    left, top = (width_out - width) // 2, (height_out - height) // 2
    result = np.zeros((height_out, width_out, 4), dtype=np.float32)
    region = result[top : top + height, left : left + width]
    np.multiply(pixels, np.float32(1 / 255), out=region)
    region[..., :3] *= region[..., 3:]
    return result


def _metadata(path: Path) -> dict:
    """Read the picture size, rejecting orientations and color transfers that would look wrong."""
    if path.suffix.lower() == ".png":
        with Image.open(path, formats=("PNG",)) as png:
            if getattr(png, "is_animated", False):
                raise ValueError("Use a static PNG or video, not an animated PNG")
            return {"width": png.width, "height": png.height}
    stream = probe_stream(path)
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A") or any(
        item.get("rotation", 0) for item in stream.get("side_data_list", [])
    ):
        raise ValueError("Normalize overlay rotation and pixel aspect first")
    if stream.get("color_transfer") not in (None, "unknown", "unspecified", "bt709", "iec61966-2-1"):
        raise ValueError("Expected an SDR overlay; convert the transfer function before preview")
    if any(k.lower() == "alpha_mode" and v == "1" for k, v in stream.get("tags", {}).items()):
        raise ValueError("Convert tagged WebM alpha to a straight-alpha MOV before preview")
    if stream.get("color_primaries") == "bt2020":
        if stream.get("color_space") != "bt2020nc" or stream.get("color_transfer") != "bt709":
            raise ValueError("Expected fully tagged BT.2020 SDR or BT.709")
        if stream["pix_fmt"].startswith(("yuva", "gbrap")):
            raise ValueError("Convert wide-gamut alpha footage to BT.709 first")
    return stream


def _decode(path: Path, meta: dict, w: int, h: int, rate: Fraction, position: float,
            take: int) -> Generator[bytes, None, None]:
    """Read `take` straight RGBA frames of the given size from source second `position`."""
    # Never advance to the next input tick when the trim falls between timestamps.
    filters = [
        f"setpts=PTS-STARTPTS-floor({position:.15g}/TB+1e-8)",
        f"fps={rate}:start_time=0:round=up:eof_action=pass",
        "setpts=PTS-STARTPTS",
    ]
    if meta.get("color_primaries") == "bt2020":
        filters.append("colorspace=all=bt709:format=yuv444p")
    filters += [f"scale={w}:{h}", "format=rgba"]
    frame_bytes = w * h * 4
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-i", str(path), "-map", "0:V:0", "-an",
        "-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(take), "-f", "rawvideo", "pipe:1",
    ]
    with TemporaryFile() as log, processes.popen(command, stdout=subprocess.PIPE, stderr=log) as proc:
        assert proc.stdout is not None
        try:
            for _ in range(take):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    log.seek(0)
                    raise ValueError(
                        f"Overlay {path.name} ended early or failed to decode: "
                        + log.read(600).decode(errors="replace")
                    )
                yield raw
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def _reader(path: Path, rate: Fraction, width: int, height: int, count: int, position: float, mode: BlendMode,
            opacity: float, change: Optional[Change]) -> Iterator[Change]:
    """Yield a function that blends the overlay into increasing float RGB frames, local frame zero first."""
    meta = _metadata(path)
    still = path.suffix.lower() == ".png"
    w, h = _fit(meta["width"], meta["height"], width, height, still)
    with ExitStack() as resources:
        if still:
            if position:
                raise ValueError("A static PNG must start at source time zero")
            with Image.open(path, formats=("PNG",)) as png:
                image = png.convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
                canvas = _canvas(np.asarray(image), width, height)
        else:
            if meta.get("duration_ts") is not None:
                duration = Fraction(meta["duration_ts"]) * Fraction(meta["time_base"])
                if count > ceil((duration - Fraction(position).limit_denominator(10**9)) * rate):
                    raise ValueError("Overlay exceeds the source duration")
            frames = _decode(path, meta, w, h, rate, position, count)
            resources.callback(frames.close)

        next_offset = 0

        def process(rgb: np.ndarray, offset: int) -> np.ndarray:
            nonlocal next_offset
            if still:
                pixels = canvas
            else:
                for _ in range(next_offset, offset):
                    next(frames)
                next_offset = offset + 1
                raw = np.frombuffer(next(frames), np.uint8).reshape(h, w, 4)
                pixels = _canvas(raw, width, height)
            if change is not None:
                changed = change(pixels.copy(), offset)
                if not isinstance(changed, np.ndarray) or changed.shape != pixels.shape:
                    raise ValueError("Return an RGBA layer of the same size from change.")
                pixels = changed.astype(np.float32, copy=False)
            output = np.concatenate((rgb, np.ones_like(rgb[..., :1])), axis=2)
            merge_layer(output, pixels * opacity if opacity != 1 else pixels, blend_mode=mode)
            return output[..., :3]

        yield process


def open_overlay(
    path: Path, reference: str, rate: Fraction, width: int, height: int, start: int, count: int, mode: BlendMode, *,
    opacity: float = 0.5, peak_frame: Optional[int] = None, source_start: Optional[float] = None,
    change: Optional[Change] = None,
) -> tuple[float, AbstractContextManager[Change]]:
    """Choose where the overlay starts and prepare its reader.

    Args:
        reference: The path as the script wrote it. Library overlays put their strongest moment in the middle.
        start: Output frame of the first overlay frame.
        count: Length in output frames.
        peak_frame: Output frame of the strongest moment.
        source_start: First source second, which overrides automatic timing.
        change: Function of the premultiplied RGBA layer and the local frame that returns a new layer.

    Returns:
        The chosen source second and a context manager. It yields a function of a float RGB picture and its
        local frame, which returns the blended picture.
    """
    if peak_frame is not None and not start <= peak_frame < start + count:
        raise ValueError("peak_frame must be inside the overlay window.")
    position = source_start or 0.0
    if position < 0:
        raise ValueError("Use a nonnegative source start.")
    if source_start is None and (
        peak_frame is not None or reference.replace("\\", "/").startswith(("shared:overlays/", "project:", "overlays/"))
    ):
        local = count // 2 if peak_frame is None else peak_frame - start
        position = source_offset(path, mode, rate, count, local)
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between 0 and 1.")
    return position, _reader(path, rate, width, height, count, position, mode, opacity, change)
