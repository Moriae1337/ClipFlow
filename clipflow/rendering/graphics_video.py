"""Assemble rendered graphics into editable video layers."""

import subprocess
from fractions import Fraction
from pathlib import Path


def assemble_graphics_command(
    frames: Path,
    output: Path,
    fps: Fraction,
) -> list[str]:
    """Build a silent QTRLE MOV command for numbered PNG frames."""
    if not 1 <= fps <= 240:
        raise ValueError("Expected a frame rate from 1 to 240")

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
        "qtrle",
        "-pix_fmt",
        "argb",
        str(output),
    ]


def assemble_graphics_video(
    frames: Path,
    output: Path,
    fps: Fraction,
    timeout: int = 300,
) -> Path:
    """Encode a validated PNG sequence without replacing existing media.

    :param timeout: Maximum FFmpeg execution time in seconds.
    """
    if type(timeout) is not int or timeout < 1:
        raise ValueError("Expected a positive timeout in seconds")

    if output.suffix.lower() != ".mov":
        raise ValueError("Expected a MOV output")

    if output.exists():
        raise FileExistsError(output)

    command = assemble_graphics_command(frames, output, fps)

    try:
        result = subprocess.run(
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
