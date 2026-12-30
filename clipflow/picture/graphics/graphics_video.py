"""Run graphics renderers and check the video they produce."""

import os
import signal
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from clipflow.core import processes


def stop_render(proc: subprocess.Popen) -> None:
    """Attempt to stop the spawned render tree and reap its parent."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            processes.run(
                [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=processes.HIDDEN,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def assemble_graphics_command(
    frames: Path,
    output: Path,
    fps: Fraction,
    pixels: str = "argb",
) -> list[str]:
    """Build a silent lossless MOV command for numbered PNG frames.

    Args:
        pixels: "argb" writes QTRLE. "bgra" and the opaque "bgr0" write FFV1, 4 to 5 times smaller on 3D pictures.
    """
    if not 1 <= fps <= 240:
        raise ValueError("Expected a frame rate from 1 to 240")

    codec = ["qtrle"] if pixels == "argb" else ["ffv1", "-level", "3", "-g", "1", "-slices", "16"]
    return [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-framerate",
        str(fps),
        "-start_number",
        "1",
        "-i",
        str(frames / "frame_%06d.png"),
        "-an",
        "-c:v",
        *codec,
        "-pix_fmt",
        pixels,
        str(output),
    ]


def assemble_graphics_video(
    frames: Path,
    output: Path,
    fps: Fraction,
    timeout: int = 300,
    pixels: str = "argb",
) -> Path:
    """Encode a validated PNG sequence without replacing existing media.

    Args:
        pixels: The pixel format, as in `assemble_graphics_command`.
        timeout: Maximum FFmpeg execution time in seconds.
    """
    if type(timeout) is not int or timeout < 1:
        raise ValueError("Expected a positive timeout in seconds")

    if output.suffix.lower() != ".mov":
        raise ValueError("Expected a MOV output")

    if output.exists():
        raise FileExistsError(output)

    command = assemble_graphics_command(frames, output, fps, pixels)

    try:
        result = processes.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"FFmpeg exceeded {timeout} seconds"
        ) from exc

    if result.returncode:
        detail = result.stderr[-4096:].decode(errors="replace")
        raise RuntimeError(f"FFmpeg failed: {detail.strip()}")

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Missing or empty graphics MOV")

    return output
