"""Render trusted Blender scenes in background mode: a whole movie or a few preview frames."""

import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import Callable, Literal, Optional
from uuid import uuid4

from clipflow.core import processes
from clipflow.picture.blender.blender_checks import (
    check_grid,
    check_preview_frames,
    probe_blender_scene,
    validate_blender_frames,
    validate_blender_scene,
)
from clipflow.picture.blender.executable import blender_command
from clipflow.picture.graphics.graphics_video import assemble_graphics_video, stop_render
from clipflow.picture.rendering.alpha_overlays import probe_layer_media

logger = logging.getLogger(__name__)
DEVICE_RUNTIME = Path(__file__).with_name("device_runtime.py")
_CARD_FAILED = re.compile(rb"out of memory|(cuda|optix|hip|metal|oneapi|gpu|device)[^\r\n]{0,80}(error|fail|lost|invalid)"
                          rb"|(error|fail)[^\r\n]{0,80}(cuda|optix|hip|metal|oneapi|gpu)", re.IGNORECASE)


def uses_card() -> bool:
    """Tell whether Cycles may use a graphics card. `CLIPFLOW_BLENDER_DEVICE=cpu` turns it off."""
    choice = os.environ.get("CLIPFLOW_BLENDER_DEVICE", "auto").strip().lower() or "auto"
    if choice not in ("auto", "cpu"):
        raise ValueError("CLIPFLOW_BLENDER_DEVICE must be auto or cpu.")
    return choice == "auto"


def blender_render_command(
    executable: Path,
    script: Path,
    parameters: Path,
    output: Path,
    mode: Literal["preview", "final"] = "final",
    *,
    preview_frames: Optional[tuple[int, ...]] = None,
    scale_percent: Optional[int] = None,
    card: bool = False,
) -> list[str]:
    """Build a Blender scene render command without executing it.

    Args:
        card: Let Cycles use a supported graphics card.
    """
    if mode not in ("preview", "final"):
        raise ValueError("Unsupported Blender render mode")

    if preview_frames is not None:
        if mode != "preview":
            raise ValueError("Multiple frames require preview mode")

        if not 1 <= len(preview_frames) <= 16:
            raise ValueError("Expected 1 to 16 preview frames")

        if any(type(i) is not int or i < 1 for i in preview_frames):
            raise ValueError("Expected positive frame numbers")

        if len(set(preview_frames)) != len(preview_frames):
            raise ValueError("Duplicate preview frames")

    if scale_percent is not None:
        if mode != "preview":
            raise ValueError("Scaling requires preview mode")

        if type(scale_percent) is not int or not 1 <= scale_percent <= 100:
            raise ValueError("Expected preview scale from 1 to 100")

    command = [
        *blender_command(executable),
        *(("--python", str(DEVICE_RUNTIME)) if card else ()),
        "--python",
        str(script),
        "--",
        "--parameters",
        str(parameters),
        "--output",
        str(output),
        "--mode",
        mode,
    ]

    if preview_frames is not None:
        command.extend([
            "--frames",
            ",".join(str(i) for i in preview_frames),
        ])

    if scale_percent is not None:
        command.extend(["--scale-percent", str(scale_percent)])

    return command


def _monitored_render(command, *, frames: Path, timeout: int, progress: Callable[[int], None], **kwargs):
    """Report observed frame files and stop the render tree on interruption."""
    deadline = time.monotonic() + timeout
    with processes.popen(command, start_new_session=os.name != "nt", **kwargs) as proc:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                try:
                    status = proc.wait(timeout=min(1, remaining))
                except subprocess.TimeoutExpired:
                    progress(sum(1 for _ in frames.glob("frame_*.png")))
                else:
                    return subprocess.CompletedProcess(command, status)
        except BaseException:
            stop_render(proc)
            raise


def render_blender(
    *,
    executable: Path,
    script: Path,
    parameters: Path,
    output_root: Path,
    mode: Literal["preview", "final"] = "final",
    preview_frames: Optional[tuple[int, ...]] = None,
    scale_percent: Optional[int] = None,
    trusted: bool = False,
    timeout: int = 1800,
    progress: Optional[Callable[[int], None]] = None,
) -> Path:
    """Run a trusted Blender script in a fresh output directory.

    Args:
        timeout: Maximum execution time in seconds.

    Returns:
        Output directory pending media validation.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    if type(timeout) is not int or timeout < 1:
        raise ValueError("Expected a positive timeout in seconds")

    executable = executable.resolve(strict=True)
    script = script.resolve(strict=True)
    parameters = parameters.resolve(strict=True)
    output_root = output_root.resolve(strict=True)

    for path in (executable, script, parameters):
        if not path.is_file():
            raise FileNotFoundError(path)

    if script.suffix.lower() != ".py":
        raise ValueError("Expected a Blender Python script")

    if parameters.suffix.lower() != ".json":
        raise ValueError("Expected a JSON parameters file")

    if output_root.is_relative_to(script.parent):
        raise ValueError("Keep render output outside the scene directory")

    def attempt(card: bool, seconds: float) -> tuple[Path, int, bytes]:
        work = output_root / ("blender-" + uuid4().hex)
        command = blender_render_command(
            executable, script, parameters, work, mode,
            preview_frames=preview_frames, scale_percent=scale_percent, card=card,
        )
        work.mkdir()
        return work, *_execute(command, work, script.parent, seconds, progress)

    started = time.monotonic()
    card = uses_card()
    work, status, detail = attempt(card, timeout)
    if status and card and _CARD_FAILED.search(detail):
        # A scene can need more memory than the card has. The processor renders the same picture.
        logger.warning("Blender could not finish on the graphics card, so the processor renders the scene.")
        shutil.rmtree(work, ignore_errors=True)
        work, status, detail = attempt(False, max(1, timeout - (time.monotonic() - started)))
    if status:
        raise RuntimeError(f"Blender failed ({status}): {detail.decode(errors='replace').strip()}")
    return work


def _execute(command, work: Path, folder: Path, timeout: float, progress) -> tuple[int, bytes]:
    """Run one render and return its exit status with the end of its log."""
    with TemporaryFile() as log:
        try:
            options = dict(
                cwd=folder, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if progress is None:
                result = processes.run(command, **options)
            else:
                result = _monitored_render(command, frames=work / "frames", progress=progress, **options)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Blender exceeded {timeout:g} seconds"
            ) from exc

        log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
        return result.returncode, log.read(4096)


def _assemble_blender_video(
    output: Path, *, width: int, height: int, fps: Fraction, duration_frames: int,
    require_transparency: bool, timeout: int,
) -> tuple[Path, bool]:
    """Keep the observed PNG transparency for revision metadata."""
    report = validate_blender_frames(
        output,
        width=width,
        height=height,
        duration_frames=duration_frames,
        require_transparency=require_transparency,
    )

    movie = assemble_graphics_video(
        output / "frames",
        output / "render.mov",
        fps,
        timeout=timeout,
    )

    media = probe_layer_media(movie)

    if media.size != (width, height):
        raise ValueError("Unexpected rendered video dimensions")

    if len(media.pts) != duration_frames:
        raise ValueError("Unexpected rendered video frame count")

    if media.has_audio:
        raise ValueError("Graphics layer must be silent")

    if (media.codec, media.pixel_format) != ("qtrle", "argb"):
        raise ValueError("Expected QTRLE with ARGB")

    for index, pts in enumerate(media.pts):
        if pts * media.tick != Fraction(index, 1) / fps:
            raise ValueError(f"Unexpected timing at frame {index}")

    if media.end * media.tick != duration_frames / fps:
        raise ValueError("Unexpected rendered video duration")

    return movie, report["transparent"]


@dataclass(frozen=True)
class BlenderRenderResult:
    """Describe a validated Blender render and its editable scene."""

    directory: Path
    scene: Path
    movie: Path
    width: int
    height: int
    fps: Fraction
    duration_frames: int
    external_assets: tuple[str, ...]
    transparent: bool = False


def render_blender_graphics(
    *,
    executable: Path,
    script: Path,
    parameters: Path,
    output_root: Path,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
    require_transparency: bool = False,
    trusted: bool = False,
    timeout: int = 1800,
    assembly_timeout: int = 300,
    progress: Optional[Callable[[int], None]] = None,
) -> BlenderRenderResult:
    """Render and validate an editable Blender graphics scene.

    Args:
        timeout: Maximum Blender render time in seconds.
        assembly_timeout: Maximum FFmpeg time in seconds.

    Returns:
        Validated scene, video and external dependencies.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    check_grid(width, height, duration_frames)

    if not 1 <= fps <= 240:
        raise ValueError("Expected a frame rate from 1 to 240")

    if type(assembly_timeout) is not int or assembly_timeout < 1:
        raise ValueError("Expected a positive assembly timeout")

    work = render_blender(
        executable=executable,
        script=script,
        parameters=parameters,
        output_root=output_root,
        trusted=trusted,
        timeout=timeout,
        progress=progress,
    )

    scene = work / "scene.blend"

    if not scene.is_file() or scene.stat().st_size == 0:
        raise RuntimeError("Missing or empty Blender scene")

    metadata = probe_blender_scene(executable, scene)

    validated = validate_blender_scene(
        metadata,
        width=width,
        height=height,
        fps=fps,
        duration_frames=duration_frames,
    )

    movie, transparent = _assemble_blender_video(
        work,
        width=width,
        height=height,
        fps=fps,
        duration_frames=duration_frames,
        require_transparency=require_transparency,
        timeout=assembly_timeout,
    )

    return BlenderRenderResult(
        directory=work,
        scene=scene,
        movie=movie,
        width=width,
        height=height,
        fps=fps,
        duration_frames=duration_frames,
        external_assets=tuple(validated["external_assets"]),
        transparent=transparent,
    )


@dataclass(frozen=True)
class BlenderPreviewResult:
    """Describe validated preview images in request order."""

    directory: Path
    images: tuple[Path, ...]
    frames: tuple[int, ...]
    width: int
    height: int
    scale_percent: int


def preview_blender_graphics(
    *,
    executable: Path,
    script: Path,
    parameters: Path,
    output_root: Path,
    width: int,
    height: int,
    duration_frames: int,
    frames: tuple[int, ...],
    scale_percent: int = 50,
    require_transparency: bool = False,
    trusted: bool = False,
    timeout: int = 300,
    progress: Optional[Callable[[int], None]] = None,
) -> BlenderPreviewResult:
    """Render selected scene frames in one Blender process.

    Args:
        frames: One-based scene frames in requested order.
        scale_percent: Percentage of the final canvas dimensions.
        timeout: Maximum execution time in seconds.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    check_grid(width, height, duration_frames)

    if type(scale_percent) is not int or not 1 <= scale_percent <= 100:
        raise ValueError("Expected preview scale from 1 to 100")

    check_preview_frames(frames, duration_frames)

    preview_width = width * scale_percent // 100
    preview_height = height * scale_percent // 100

    if min(preview_width, preview_height) < 1:
        raise ValueError("Preview dimensions are too small")

    work = render_blender(
        executable=executable,
        script=script,
        parameters=parameters,
        output_root=output_root,
        mode="preview",
        preview_frames=frames,
        scale_percent=scale_percent,
        trusted=trusted,
        timeout=timeout,
        progress=progress,
    )

    validate_blender_frames(
        work,
        width=preview_width,
        height=preview_height,
        duration_frames=duration_frames,
        preview_frames=frames,
        require_transparency=require_transparency,
    )

    images = tuple(
        work / "frames" / f"frame_{i:06d}.png"
        for i in frames
    )

    return BlenderPreviewResult(
        directory=work,
        images=images,
        frames=frames,
        width=preview_width,
        height=preview_height,
        scale_percent=scale_percent,
    )
