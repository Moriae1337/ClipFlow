"""Own one Blender process and encode silent review clips."""

import json
import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any

from PIL import Image

from clipflow.core import processes
from clipflow.picture.blender.executable import blender_command
from clipflow.picture.graphics.graphics_video import stop_render


class BlenderWorker:
    """Serialize commands over stdin, keeping Blender logs off the MCP transport."""

    def __init__(self, executable: Path, blend: Path):
        self.temp = TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.log = TemporaryFile()
        runtime = Path(__file__).with_name("live_runtime.py")
        try:
            self.process = processes.popen(
                [*blender_command(executable), str(blend), "--python", str(runtime), "--", str(self.folder)],
                stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT,
                creationflags=processes.HIDDEN, start_new_session=os.name != "nt",
            )
        except BaseException:
            self.log.close()
            self.temp.cleanup()
            raise

    def call(self, request: dict, timeout: int = 120, check=None) -> dict:
        """Wait for an atomic reply or raise so the owner can discard the worker."""
        reply = self.folder / "reply.json"
        reply.unlink(missing_ok=True)
        (self.folder / "command.json").write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        commands: Any = self.process.stdin
        commands.write(b"run\n")
        commands.flush()
        deadline = time.monotonic() + timeout
        while not reply.exists():
            if check:
                check()
            if self.process.poll() is not None:
                self.log.seek(max(0, self.log.seek(0, os.SEEK_END) - 1500))
                raise RuntimeError("Blender stopped: " + self.log.read().decode(errors="replace"))
            if time.monotonic() >= deadline:
                raise TimeoutError("Blender live operation timed out")
            time.sleep(0.05)
        if reply.stat().st_size > 512 * 1024:
            raise ValueError("Blender report too large")
        data = json.loads(reply.read_bytes())
        if "error" in data:
            raise ValueError(data["error"])
        return data["inspection"]

    def close(self):
        """Close the pipe normally, then reap an unresponsive process."""
        try:
            self.process.stdin.close()
            self.process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            stop_render(self.process)
        finally:
            self.log.close()
            self.temp.cleanup()


def verify_samples(folder: Path, frames: list[int], width: int, height: int) -> dict:
    """Report transparent, black and repeated samples by original Blender frame."""
    previous = None
    review: dict[str, list[int]] = {"transparent": [], "black": [], "same_as_previous": []}
    for index, frame in enumerate(frames):
        path = folder / f"{index:06d}.png"
        if path.resolve() != path or not path.is_file():
            raise ValueError("Missing or redirected draft frame")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError("Unexpected draft frame format or size")
            rgba = image.convert("RGBA")
            if not rgba.getchannel("A").getbbox():
                review["transparent"].append(frame)
            elif not rgba.convert("RGB").getbbox():
                review["black"].append(frame)
            pixels = rgba.tobytes()
            if previous == pixels:
                review["same_as_previous"].append(frame)
            previous = pixels
    return review


def encode_draft(folder: Path, count: int, rate: Fraction) -> Path:
    """Encode an opaque review proxy and check its decoded cadence."""
    target = folder / "draft.mp4"
    result = processes.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", str(rate),
         "-i", str(folder / "%06d.png"), "-frames:v", str(count), "-an",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(target)],
        capture_output=True, creationflags=processes.HIDDEN, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1200:])
    probe = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(target)],
        capture_output=True, check=True, creationflags=processes.HIDDEN, timeout=60,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    if int(stream["nb_read_frames"]) != count or Fraction(stream["avg_frame_rate"]) != rate:
        raise ValueError("Draft frame count or rate mismatch")
    return target
