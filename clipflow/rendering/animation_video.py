"""Stream CFR animation previews through the local FFmpeg installation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from clipflow.animation.model import Animation
from clipflow.rendering.animation import apply_animation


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
    if any(stream.get(name, "unknown") not in ("bt709", "unknown", "unspecified")
           for name in ("color_space", "color_transfer", "color_primaries")):
        raise ValueError("Convert source to SDR BT.709 before rendering this preview.")
    return stream


def decode_command(source: Path, plan: Animation, frames: list[int] | None = None) -> list[str]:
    """Use one presentation clock for full previews and sparse review."""
    filters = [f"fps={plan.rate.fps}:start_time=0"]
    if frames:
        filters.append("select='" + "+".join(f"eq(n,{i})" for i in frames) + "'")
    filters.extend(["scale=in_color_matrix=bt709:out_range=full", "format=rgb24"])
    return ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n",
            "-ss", str(plan.source_start), "-i", str(source), "-map", "0:V:0", "-vf", ",".join(filters),
            "-fps_mode", "passthrough", "-frames:v", str(len(frames) if frames else plan.frames),
            "-f", "rawvideo", "pipe:1"]


def render_video(source: Path, destination: Path, plan: Animation) -> dict:
    """Render full-size square-pixel SDR MP4, keeping the first audio track when present."""
    stream = preview_stream(source)
    width, height = stream["width"], stream["height"]
    if destination.exists():
        raise FileExistsError(destination)
    fps = plan.rate.fps
    duration = float(plan.frames / fps)
    base = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-n"]
    trim = ["-ss", str(plan.source_start), "-i", str(source)]
    decode = decode_command(source, plan)
    with TemporaryDirectory(dir=destination.parent) as directory, TemporaryFile() as log:
        temp = Path(directory) / "animation.mp4"
        encode = [*base, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                  "-framerate", str(fps), "-i", "pipe:0", *trim, "-map", "0:v:0", "-map", "1:a:0?",
                  "-t", f"{duration:.12f}", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                  "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-c:v", "libx264", "-crf", "16", "-preset", "fast", "-c:a", "aac",
                  "-movflags", "+faststart", str(temp)]
        reader = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=log)
        try:
            writer = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=log)
            try:
                size = width * height * 3
                for frame in range(plan.frames):
                    data = reader.stdout.read(size)
                    if len(data) != size:
                        raise ValueError(f"Source ended at output frame {frame} of {plan.frames}. Check trim and FPS.")
                    rgb = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255
                    result = apply_animation(rgb, plan, frame)
                    writer.stdin.write(np.rint(result * 255).clip(0, 255).astype(np.uint8).tobytes())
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
        if int(probe_video(temp).get("nb_frames", -1)) != plan.frames:
            raise RuntimeError("Encoded duration differs from the editable plan.")
        temp.rename(destination)
    return {"video": str(destination), "frames": plan.frames, "fps": str(fps), "duration": duration,
            "width": width, "height": height, "format": "8-bit SDR BT.709, opacity over black",
            "assumed_bt709": any(stream.get(k) != "bt709" for k in ("color_space", "color_transfer", "color_primaries"))}
