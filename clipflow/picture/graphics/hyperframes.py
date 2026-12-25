"""Build commands for rendering editable HyperFrames graphics."""

import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.layer import VisualLayer
from clipflow.picture.graphics.graphics_video import assemble_graphics_command
from clipflow.picture.graphics.graphics_video import stop_render as _stop_render
from clipflow.picture.rendering.alpha_overlays import probe_layer_media
from clipflow.picture.rendering.overlay_sources import sample_source_alpha

GraphicsProfile = Literal["lossless", "prores"]
STAGE_TIMEOUT = 300  # Seconds for the render, and again for the assembly.


def hyperframes_command(
    node: Path,
    cli: Path,
    parameters: Path,
    output: Path,
    fps: Fraction,
    profile: GraphicsProfile = "lossless",
) -> list[str]:
    """Build a HyperFrames render command without executing it."""
    if profile not in ("lossless", "prores"):
        raise ValueError("Unsupported graphics profile")

    if not 1 <= fps <= 240:
        raise ValueError("Expected a frame rate from 1 to 240")

    return [
        str(node),
        str(cli),
        "render",
        "--format",
        "png-sequence" if profile == "lossless" else "mov",
        "--fps",
        str(fps),
        "--workers",
        "2",
        "--no-browser-gpu",
        "--variables-file",
        str(parameters),
        "--quiet",
        "--output",
        str(output),
    ]


def _run_render(stage: str, command: list[str], cwd: Path, env: dict[str, str]) -> None:
    """Run one stage and include the end of its log on failure."""
    with (
        TemporaryFile() as log,
        processes.popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ) as proc,
    ):
        try:
            status = proc.wait(timeout=STAGE_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            _stop_render(proc)
            raise TimeoutError(f"{stage} exceeded {STAGE_TIMEOUT} seconds") from exc
        except BaseException:
            _stop_render(proc)
            raise
        if status:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 2048))
            detail = log.read(2048).decode(errors="replace").strip()
            raise RuntimeError(f"{stage} failed ({status}): {detail}")


def render_hyperframes(
    *,
    node: Path,
    cli: Path,
    scene: Path,
    parameters: Path,
    output_root: Path,
    fps: Fraction,
    trusted: bool = False,
    profile: GraphicsProfile = "lossless",
) -> Path:
    """Render trusted local HTML into a fresh staging directory.

    Returns:
        Unverified MOV path. Intermediate files remain for validation.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted HyperFrames scenes")

    scene = scene.resolve(strict=True)
    output_root = output_root.resolve(strict=True)
    if output_root.is_relative_to(scene):
        raise ValueError("Keep render output outside the scene directory")
    node = node.resolve(strict=True)
    cli = cli.resolve(strict=True)
    parameters = parameters.resolve(strict=True)
    for path in (node, cli, scene / "index.html", parameters):
        if not path.is_file():
            raise FileNotFoundError(path)

    work = output_root / ("hyperframes-" + uuid4().hex)
    frames = work / "frames"
    movie = work / "title.mov"
    target = frames if profile == "lossless" else movie
    command = hyperframes_command(node, cli, parameters, target, fps, profile)
    env = os.environ.copy()
    env.update(HYPERFRAMES_NO_TELEMETRY="1", CI="1")
    env["PATH"] = str(node.parent) + os.pathsep + env.get("PATH", "")
    work.mkdir()
    _run_render("HyperFrames", command, scene, env)
    if profile == "lossless":
        if not (frames / "frame_000001.png").is_file():
            raise RuntimeError("HyperFrames produced no first PNG frame")
        _run_render("FFmpeg", assemble_graphics_command(frames, movie, fps), work, env)
    if not movie.is_file() or movie.stat().st_size == 0:
        raise RuntimeError("Missing or empty rendered MOV")
    return movie


def validate_graphics_render(
    movie: Path,
    *,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
    profile: GraphicsProfile = "lossless",
    require_transparency: bool = True,
) -> dict:
    """Validate an overlay against its requested output frame grid."""
    media = probe_layer_media(movie)

    if media.size != (width, height):
        raise ValueError(f"Expected {width}x{height}, got {media.size}")
    if len(media.pts) != duration_frames:
        raise ValueError(f"Expected {duration_frames} frames, got {len(media.pts)}")
    if media.has_audio:
        raise ValueError("Graphics overlay must be silent")
    if not 1 <= fps <= 240:
        raise ValueError("Invalid graphics frame rate")

    for index, pts in enumerate(media.pts):
        if pts * media.tick != Fraction(index, 1) / fps:
            raise ValueError(f"Unexpected timing at frame {index}")
    if media.end * media.tick != duration_frames / fps:
        raise ValueError("Unexpected graphics duration")

    if profile == "lossless":
        if (media.codec, media.pixel_format) != ("qtrle", "argb"):
            raise ValueError("Expected QTRLE with ARGB")
    elif profile == "prores":
        if media.codec != "prores" or not media.pixel_format.startswith("yuva444p"):
            raise ValueError("Expected ProRes 4444 with alpha")
    else:
        raise ValueError("Unsupported graphics profile")

    layer = VisualLayer(id="graphics", source_id=movie.name, duration_frames=duration_frames)
    scene = Composition(
        id="graphics",
        width=width,
        height=height,
        fps_num=fps.numerator,
        fps_den=fps.denominator,
        duration_frames=duration_frames,
        layers=(layer,),
    )
    alpha = sample_source_alpha(movie, layer, scene)
    transparent = min(alpha) < 255
    if require_transparency and not transparent:
        raise ValueError("No transparency detected in sampled frames")

    return {
        "width": width,
        "height": height,
        "fps": str(fps),
        "duration_frames": duration_frames,
        "codec": media.codec,
        "pixel_format": media.pixel_format,
        "sampled_transparency": transparent,
        "alpha_samples": list(alpha),
        "timing_verified": True,
    }
