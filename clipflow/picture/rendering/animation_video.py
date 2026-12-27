"""Apply editable SDR effects to presentation frames and stream them through FFmpeg."""

from __future__ import annotations

import json
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any, Callable, Optional

import cv2
import numpy as np

from clipflow.core import processes
from clipflow.core.contracts.animation import DEFAULT_GRADIENT, Animation, Effect
from clipflow.core.contracts.effects.blur import (
    BlurSample,
    DirectionalBlurSample,
    SharpenSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.lights import LIGHT_CONTROLS, LightSample
from clipflow.core.contracts.effects.transform import Transform2D
from clipflow.core.files import StagingDirectory, cached_by_file
from clipflow.picture.rendering.grade import PrimaryGrade, SelectiveColor, apply_selective, map_rgb
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, mask_coverage

PROFILES = {
    "preview": (".mp4", "8-bit H.264, AAC"),
    "prores": (".mov", "10-bit ProRes 422 HQ, PCM"),
    "ffv1": (".mkv", "16-bit RGB FFV1, PCM"),
}


def has_audio(path: Path) -> bool:
    """Check whether the first audio stream exists for an OTIO reference."""
    result = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
         "-of", "json", str(path)], capture_output=True, timeout=60, check=True,
    )
    return bool(json.loads(result.stdout)["streams"])


def probe_stream(path: Path) -> dict:
    """Return stream metadata for the first non-cover picture."""
    return dict(_first_stream(path))


@cached_by_file
def _first_stream(path: Path) -> dict:
    info = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True, timeout=60, check=True,
    )
    streams = json.loads(info.stdout)["streams"]
    if not streams:
        raise ValueError("No video stream.")
    return streams[0]


def shown_size(stream: dict) -> tuple[int, int]:
    """Return the width and height a player shows, after rotation and pixel aspect."""
    width, height = stream["width"], stream["height"]
    across, down = (int(n) for n in stream.get("sample_aspect_ratio", "1:1").split(":"))
    if across and down:
        width = round(width * across / down)
    if any(side.get("rotation", 0) % 180 for side in stream.get("side_data_list", [])):
        width, height = height, width
    return width, height


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def preview_stream(source: Path) -> dict:
    """Require an upright square-pixel SDR source for rendering and analysis."""
    stream = probe_stream(source)
    width, height = stream["width"], stream["height"]
    if width % 2 or height % 2 or not 0 < width * height <= 4096 * 2160:
        raise ValueError("Preview requires even dimensions up to 4096 × 2160 pixels in area.")
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1") or any(
        side.get("rotation", 0) % 360 for side in stream.get("side_data_list", [])
    ):
        raise ValueError("Normalize rotation and pixel aspect before animation.")
    if stream.get("color_space", "unknown") not in ("bt709", "unknown", "unspecified", "gbr", "rgb") or any(
        stream.get(name, "unknown") not in ("bt709", "unknown", "unspecified")
        for name in ("color_transfer", "color_primaries")
    ):
        raise ValueError("Convert source to SDR BT.709 before rendering this preview.")
    return stream


def decode_command(source: Path, plan: Animation, frames: Optional[list[int]] = None,
                   pixel_format: str = "rgb24", *, ranges: Optional[list[tuple[int, int]]] = None) -> list[str]:
    """Use one presentation clock for full previews and sparse review."""
    filters = [f"fps={plan.rate.fps}:start_time=0"]
    count = len(frames) if frames else plan.frames
    if ranges:
        count = sum(end - start + 1 for start, end in ranges)
        filters.append("select='" + "+".join(f"between(n,{a},{b})" for a, b in ranges) + "'")
    elif frames:
        filters.append("select='" + "+".join(f"eq(n,{i})" for i in frames) + "'")
    filters.extend(["scale=in_color_matrix=bt709:out_range=full", "format=" + pixel_format])
    return ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n",
            "-ss", str(plan.source_start), "-i", str(source), "-map", "0:V:0", "-vf", ",".join(filters),
            "-fps_mode", "passthrough", "-frames:v", str(count),
            "-f", "rawvideo", "pipe:1"]


def _codec(profile: str) -> list[str]:
    rgb = profile == "ffv1"
    matrix = "gbr" if rgb else "bt709"
    params = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=" + matrix
    if rgb:
        filters = "format=gbrp16le," + params
        codec = ["-c:v", "ffv1", "-level", "3", "-slicecrc", "1", "-c:a", "pcm_s24le"]
    else:
        pix = "yuv422p10le" if profile == "prores" else "yuv420p"
        filters = "scale=out_color_matrix=bt709:out_range=tv,format=" + pix + "," + params
        codec = (["-c:v", "prores_ks", "-profile:v", "3", "-c:a", "pcm_s24le"] if profile == "prores" else
                 ["-c:v", "libx264", "-crf", "16", "-preset", "fast", "-c:a", "aac"])
        codec.extend(["-movflags", "+faststart"])
    return ["-vf", filters, "-colorspace", "rgb" if rgb else "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", *codec]


def frame_count(path: Path) -> int:
    """Fall back to packet counting for single-frame packet formats such as FFV1."""
    count = probe_stream(path).get("nb_frames")
    if count and count != "N/A":
        return int(count)
    return int(processes.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)], timeout=300
    ).strip())


def render_video(source: Path, destination: Path, plan: Animation, profile: str = "preview",
                 *, include_audio: bool = True) -> dict:
    """Render full-size square-pixel SDR, keeping the first audio track when present."""
    return render_frames(
        source, destination, plan, profile, include_audio=include_audio,
        process=lambda image, frame: apply_animation(image, plan, frame),
        # An 8-bit value survives the float round trip exactly, so untouched frames need no conversion.
        process_rgb24=lambda data, frame: None if animates(plan, frame) else data,
    )


def in_order(items, work, workers):
    """Yield `work(item)` in input order, computing a few items at once and raising the earliest failure."""
    if workers < 2:
        yield from map(work, items)
        return
    pending = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="frame") as pool:
        try:
            for item in items:
                pending.append(pool.submit(work, item))
                if len(pending) > workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def render_frames(
    source: Path, destination: Path, plan: Animation, profile: str, *,
    process: Callable[[np.ndarray, int], np.ndarray], include_audio: bool = True,
    process_rgb24: Optional[Callable[[bytes, int], Optional[bytes]]] = None, workers: int = 1,
) -> dict:
    """Use the supplied RGB frame processor on the existing CFR decode and encode path.

    Args:
        workers: Frames processed at once. Above one, the processors must not depend on frame order.
    """
    if profile not in PROFILES or destination.suffix.lower() != PROFILES[profile][0]:
        raise ValueError("Container does not match the requested animation profile.")
    stream = preview_stream(source)
    width, height = stream["width"], stream["height"]
    if destination.exists():
        raise FileExistsError(destination)
    fps = plan.rate.fps
    duration = float(plan.frames / fps)
    base = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n"]
    trim = ["-ss", str(plan.source_start), "-i", str(source)]
    pixel, dtype, maximum = ("rgb24", np.dtype("u1"), 255) if profile == "preview" else (
        "rgb48le", np.dtype("<u2"), 65535)
    decode = decode_command(source, plan, pixel_format=pixel)
    with StagingDirectory(dir=destination.parent) as directory, TemporaryFile() as log:
        temp = Path(directory) / ("animation" + destination.suffix)
        streams = [*trim, "-map", "0:v:0", "-map", "1:a:0?"] if include_audio else ["-map", "0:v:0", "-an"]
        encode = [*base, "-f", "rawvideo", "-pix_fmt", pixel, "-s", f"{width}x{height}",
                  "-framerate", str(fps), "-i", "pipe:0", *streams,
                  "-t", f"{duration:.12f}", *_codec(profile), str(temp)]
        reader: Any = processes.popen(decode, stdout=subprocess.PIPE, stderr=log)
        try:
            writer: Any = processes.popen(encode, stdin=subprocess.PIPE, stderr=log)
            try:
                size = width * height * 3 * dtype.itemsize

                def decoded():
                    for frame in range(plan.frames):
                        data = reader.stdout.read(size)
                        if len(data) != size:
                            raise ValueError(
                                f"Source ended at output frame {frame} of {plan.frames}. Check trim and FPS.")
                        yield data, frame

                def rendered(item):
                    data, frame = item
                    if profile == "preview" and process_rgb24 is not None:
                        packed = process_rgb24(data, frame)
                        if packed is not None:
                            if len(packed) != size:
                                raise ValueError("Invalid RGB24 frame size")
                            return packed
                    rgb = np.frombuffer(data, dtype=dtype).reshape(height, width, 3).astype(np.float32) / maximum
                    result = process(rgb, frame)
                    return np.rint(result * maximum).clip(0, maximum).astype(dtype).tobytes()

                for packed in in_order(decoded(), rendered, workers):
                    writer.stdin.write(packed)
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
    return {"video": str(destination), "frames": plan.frames, "fps": str(fps), "duration": duration,
            "width": width, "height": height, "format": PROFILES[profile][1] + ", SDR BT.709, opacity over black",
            "assumed_bt709": any(stream.get(k) != "bt709" for k in ("color_space", "color_transfer", "color_primaries"))}


def _process(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    kind: Any = effect.kind
    sample: Any
    if kind in LIGHT_CONTROLS:
        sample = LightSample(kind, p, 1.0, effect.tint)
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
    elif kind == "sharpen":
        sample = SharpenSample(**p)
    else:
        return _rgb_only(image, effect, p, frame)
    return apply_sample(image, sample, frame=frame, scope=id(effect))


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
    if kind == "invert":
        return 1 - image
    if kind == "hue":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + p["degrees"]) % 360
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if kind == "posterize":
        steps = round(p["levels"]) - 1
        return np.rint(image * steps) / steps
    if kind == "grain":
        random = np.random.default_rng([43 if effect.seed is None else effect.seed, frame])
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        noise = random.standard_normal(size[::-1], dtype=np.float32)
        return image + cv2.resize(noise, (w, h))[..., None] * p["amount"]
    if kind == "pixelate":
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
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
        weight = weight * mask_coverage(mask, w, h, preview=True)[..., None]
    if coverage is not None:
        weight = weight * coverage[..., None]
    return image + (processed - image) * weight


def animates(plan: Animation, frame: int) -> bool:
    """Tell whether any effect changes this frame."""
    return any(row and row["mix"] for row in (effect.sample(frame, plan.frames) for effect in plan.effects))


def apply_animation(
    image: np.ndarray, plan: Animation, frame: int, *,
    tracked_masks: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Process normalized float RGB in order, previewing opacity over black."""
    if image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty float32 RGB frame.")
    if type(frame) is not int or not 0 <= frame < plan.frames:
        raise ValueError("Frame outside animation.")
    for effect in plan.effects:
        row = effect.sample(frame, plan.frames)
        if not row or not row["mix"]:
            continue
        image = apply_timed_effect(image, effect, row, frame, tracked_masks=tracked_masks)
    return image
