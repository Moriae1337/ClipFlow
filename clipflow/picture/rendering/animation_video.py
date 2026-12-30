"""Apply editable SDR effects to presentation frames and stream them through FFmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, BinaryIO, Iterator

import cv2
import numpy as np

from clipflow.core import processes
from clipflow.core.contracts.animation import DEFAULT_GRADIENT, Animation, Effect
from clipflow.core.contracts.effects.blur import (
    BlurSample,
    DirectionalBlurSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.lights import LightSample
from clipflow.core.contracts.effects.transform import Transform2D
from clipflow.core.files import StagingDirectory
from clipflow.picture.rendering.grade import PrimaryGrade, SelectiveColor, apply_selective, map_rgb
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, mask_coverage
from clipflow.picture.rendering.stream_info import frame_count, preview_stream


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def _active_effects(plan: Animation, frame: int) -> Iterator[tuple[Effect, dict]]:
    """Sample each effect just before use so earlier rendering errors take precedence."""
    for effect in plan.effects:
        row = effect.sample(frame, plan.frames)
        if row and row["mix"]:
            yield effect, row


def _render_frames(source: BinaryIO, target: BinaryIO, plan: Animation, width: int, height: int) -> None:
    """Pass untouched RGB24 frames straight through and unpack active ones only once."""
    size = width * height * 3
    for frame in range(plan.frames):
        data = source.read(size)
        if len(data) != size:
            raise ValueError(f"Source ended at output frame {frame} of {plan.frames}. Check trim and FPS.")
        image = None
        for effect, row in _active_effects(plan, frame):
            if image is None:
                image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255
            image = apply_timed_effect(image, effect, row, frame)
        if image is not None:
            data = np.rint(image * 255).clip(0, 255).astype(np.uint8).tobytes()
        target.write(data)


def render_video(source: Path, destination: Path, plan: Animation) -> None:
    """Render a silent SDR picture before the project adds its soundtrack."""
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 animation destination.")
    stream = preview_stream(source)
    width, height = stream["width"], stream["height"]
    if destination.exists():
        raise FileExistsError(destination)
    fps = plan.rate.fps
    duration = float(plan.frames / fps)
    base = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n"]
    decode = [
        *base, "-ss", str(plan.source_start), "-i", str(source), "-map", "0:V:0",
        "-vf", f"fps={fps}:start_time=0,scale=in_color_matrix=bt709:out_range=full,format=rgb24",
        "-fps_mode", "passthrough", "-frames:v", str(plan.frames), "-f", "rawvideo", "pipe:1",
    ]
    with StagingDirectory(dir=destination.parent) as directory, TemporaryFile() as log:
        temp = Path(directory) / "animation.mp4"
        encode = [
            *base, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-map", "0:v:0", "-an", "-t", f"{duration:.12f}",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                   "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-movflags", "+faststart", str(temp),
        ]
        reader: Any = processes.popen(decode, stdout=subprocess.PIPE, stderr=log)
        try:
            writer: Any = processes.popen(encode, stdin=subprocess.PIPE, stderr=log)
            try:
                _render_frames(reader.stdout, writer.stdin, plan, width, height)
                writer.stdin.close()
                if reader.wait(timeout=60) or writer.wait(timeout=120):
                    raise RuntimeError("FFmpeg animation failed.")
            finally:
                _stop(writer)
                if not writer.stdin.closed:
                    writer.stdin.close()
        except (BrokenPipeError, RuntimeError, ValueError) as exc:
            log.seek(0)
            detail = log.read(1200).decode(errors="replace")
            if detail:
                raise ValueError(f"{exc} {detail}") from exc
            raise
        finally:
            _stop(reader)
            reader.stdout.close()
        if frame_count(temp) != plan.frames:
            raise RuntimeError("Encoded duration differs from the editable plan.")
        temp.rename(destination)


def _process(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    kind: Any = effect.kind
    sample: Any
    if kind == "flash":
        sample = LightSample(1.0, effect.tint)
    elif kind == "transform":
        sample = Transform2D(**p).sample(0, width=w, height=h)
    elif kind == "blur":
        sigma = p["sigma"] * min(h, w)
        sample = BlurSample(sigma, sigma, 0)
    elif kind == "opacity":
        sample = float(p["value"])
    elif kind == "directional_blur":
        sample = DirectionalBlurSample(**p)
    elif kind == "zoom_blur":
        sample = ZoomBlurSample(**p)
    else:
        return _rgb_only(image, effect, p, frame)
    return apply_sample(image, sample, frame=frame)


def _rgb_only(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    kind = effect.kind
    if kind == "grade":
        return PrimaryGrade(**p).apply(image.reshape(-1, 3)).reshape(image.shape).astype(np.float32)
    if kind == "look":
        gradient = effect.gradient or (None if effect.curves else DEFAULT_GRADIENT)
        mapped = map_rgb(image.reshape(-1, 3), gradient, p["gradient_mix"], effect.curves)
        return mapped.reshape(image.shape).astype(np.float32)
    if kind == "selective":
        pixels = image.reshape(-1, 3)
        rule = SelectiveColor(**{**p, "hue": p["hue"] % 360})
        return apply_selective(pixels, pixels, [rule]).reshape(image.shape)
    if kind == "grain":
        random = np.random.default_rng([43 if effect.seed is None else effect.seed, frame])
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        noise = random.standard_normal(size[::-1], dtype=np.float32)
        return image + cv2.resize(noise, (w, h))[..., None] * p["amount"]
    raise ValueError(f"No SDR renderer for {kind}.")


def apply_timed_effect(
    image: np.ndarray, effect: Effect, row: dict, frame: int, *,
    tracked_masks: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Mix one active operation at its own progress on straight RGB."""
    coverage = None
    if effect.mask_ref is not None:
        ref = effect.mask_ref
        if tracked_masks is None or ref.track_id not in tracked_masks:
            raise ValueError(f"Missing mask track: {ref.track_id}")
        mask_frame = tracked_masks[ref.track_id]
        # Outside the interval even an inverted track contributes nothing.
        if mask_frame is None:
            return image
        if mask_frame.dtype != np.uint8 or mask_frame.shape != image.shape[:2]:
            raise ValueError("Expected a matching uint8 mask frame.")
        coverage = mask_frame.astype(np.float32) / 255.0
        if ref.invert:
            coverage = 1.0 - coverage
    processed = np.clip(_process(image, effect, row["params"], frame), 0, 1)
    weight = row["mix"]
    if effect.mask:
        h, w = image.shape[:2]
        mask = effect.mask.sample(row["progress"], width=w, height=h)
        weight = weight * mask_coverage(mask, w, h)[..., None]
    if coverage is not None:
        weight = weight * coverage[..., None]
    return image + (processed - image) * weight


def apply_animation(
    image: np.ndarray, plan: Animation, frame: int, *,
    tracked_masks: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Process normalized float RGB in order, previewing opacity over black."""
    if image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty float32 RGB frame.")
    if type(frame) is not int or not 0 <= frame < plan.frames:
        raise ValueError("Frame outside animation.")
    for effect, row in _active_effects(plan, frame):
        image = apply_timed_effect(image, effect, row, frame, tracked_masks=tracked_masks)
    return image
