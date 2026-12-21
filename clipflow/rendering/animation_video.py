"""Stream CFR animation previews through the local FFmpeg installation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Callable, Optional

import numpy as np

from clipflow.animation.model import Animation
from clipflow.rendering.animation import apply_animation

PROFILES = {
    "preview": (".mp4", "8-bit H.264, AAC"),
    "prores": (".mov", "10-bit ProRes 422 HQ, PCM"),
    "ffv1": (".mkv", "16-bit RGB FFV1, PCM"),
}


def has_audio(path: Path) -> bool:
    """Check whether the first audio stream exists for an OTIO reference."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
         "-of", "json", str(path)], capture_output=True, timeout=60, check=True,
    )
    return bool(json.loads(result.stdout)["streams"])


def probe_video(path: Path) -> dict:
    """Return stream metadata for the first non-cover picture."""
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_streams", "-of", "json", str(path)],
        capture_output=True, timeout=60, check=True,
    )
    streams = json.loads(info.stdout)["streams"]
    if not streams:
        raise ValueError("No video stream.")
    return streams[0]


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def preview_stream(source: Path) -> dict:
    """Require an upright square-pixel SDR source for rendering and analysis."""
    stream = probe_video(source)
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
    count = probe_video(path).get("nb_frames")
    if count and count != "N/A":
        return int(count)
    return int(subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "V:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)], timeout=300
    ).strip())


def render_video(source: Path, destination: Path, plan: Animation, profile: str = "preview",
                 *, include_audio: bool = True) -> dict:
    """Render full-size square-pixel SDR, keeping the first audio track when present."""
    return render_frames(
        source, destination, plan, profile, include_audio=include_audio,
        process=lambda image, frame: apply_animation(image, plan, frame),
    )


def render_frames(
    source: Path, destination: Path, plan: Animation, profile: str, *,
    process: Callable[[np.ndarray, int], np.ndarray], include_audio: bool = True,
    process_rgb24: Optional[Callable[[bytes, int], Optional[bytes]]] = None,
) -> dict:
    """Use the supplied RGB frame processor on the existing CFR decode and encode path."""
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
    with TemporaryDirectory(dir=destination.parent) as directory, TemporaryFile() as log:
        temp = Path(directory) / ("animation" + destination.suffix)
        streams = [*trim, "-map", "0:v:0", "-map", "1:a:0?"] if include_audio else ["-map", "0:v:0", "-an"]
        encode = [*base, "-f", "rawvideo", "-pix_fmt", pixel, "-s", f"{width}x{height}",
                  "-framerate", str(fps), "-i", "pipe:0", *streams,
                  "-t", f"{duration:.12f}", *_codec(profile), str(temp)]
        reader = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log)
        try:
            writer = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log)
            try:
                size = width * height * 3 * dtype.itemsize
                for frame in range(plan.frames):
                    data = reader.stdout.read(size)
                    if len(data) != size:
                        raise ValueError(f"Source ended at output frame {frame} of {plan.frames}. Check trim and FPS.")
                    if profile == "preview" and process_rgb24 is not None:
                        packed = process_rgb24(data, frame)
                        if packed is not None:
                            if len(packed) != size:
                                raise ValueError("Invalid RGB24 frame size")
                            writer.stdin.write(packed)
                            continue
                    rgb = np.frombuffer(data, dtype=dtype).reshape(height, width, 3).astype(np.float32) / maximum
                    result = process(rgb, frame)
                    writer.stdin.write(np.rint(result * maximum).clip(0, maximum).astype(dtype).tobytes())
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
