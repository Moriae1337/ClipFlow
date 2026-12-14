"""Run trusted Blender operations in background mode."""

import json
import math
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryFile
from typing import Callable, Literal, Optional
from uuid import uuid4

from PIL import Image

from clipflow.rendering.graphics_video import assemble_graphics_video
from clipflow.rendering.layer_compatibility import probe_layer_media


def blender_command(executable: Path) -> list[str]:
    """Build a background Blender command."""
    return [
        str(executable),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "1",
    ]


def blender_render_command(
    executable: Path,
    script: Path,
    parameters: Path,
    output: Path,
    mode: Literal["preview", "final"] = "final",
    frame: Optional[int] = None,
    *,
    preview_frames: Optional[tuple[int, ...]] = None,
    scale_percent: Optional[int] = None,
) -> list[str]:
    """Build a Blender scene render command without executing it.

    :param frame: One-based scene frame for a single-frame preview.
    """
    if mode not in ("preview", "final"):
        raise ValueError("Unsupported Blender render mode")

    if frame is not None:
        if type(frame) is not int or frame < 1:
            raise ValueError("Expected a positive frame number")
        if mode != "preview":
            raise ValueError("Single frames require preview mode")

    if preview_frames is not None:
        if mode != "preview":
            raise ValueError("Multiple frames require preview mode")

        if frame is not None:
            raise ValueError("Choose frame or preview_frames")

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

    if frame is not None:
        command.extend(["--frame", str(frame)])

    if preview_frames is not None:
        command.extend([
            "--frames",
            ",".join(str(i) for i in preview_frames),
        ])

    if scale_percent is not None:
        command.extend(["--scale-percent", str(scale_percent)])

    return command


def probe_blender(executable: Path) -> str:
    """Check Blender's embedded Python and return its version."""
    command = [
        *blender_command(executable),
        "--python-expr",
        "import bpy\nprint('CLIPFLOW_BLENDER=' + bpy.app.version_string)",
    ]

    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )

    for line in result.stdout.splitlines():
        if line.startswith("CLIPFLOW_BLENDER="):
            return line.split("=", 1)[1]

    raise RuntimeError("Blender did not report its version")


def _monitored_render(command, *, cwd, stdout, timeout, progress, **kwargs):
    """Report observed frame files and stop the render tree on interruption."""
    frames = Path(command[command.index("--output") + 1]) / "frames"
    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, cwd=cwd, stdout=stdout, start_new_session=os.name != "nt", **kwargs) as proc:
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
            if proc.poll() is None:
                try:
                    if os.name == "nt":
                        taskkill = Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"
                        subprocess.run(
                            [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=10, creationflags=subprocess.CREATE_NO_WINDOW,
                        )
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                finally:
                    if proc.poll() is None:
                        proc.kill()
            raise


def render_blender(
    *,
    executable: Path,
    script: Path,
    parameters: Path,
    output_root: Path,
    mode: Literal["preview", "final"] = "final",
    frame: Optional[int] = None,
    preview_frames: Optional[tuple[int, ...]] = None,
    scale_percent: Optional[int] = None,
    trusted: bool = False,
    timeout: int = 1800,
    progress: Optional[Callable[[int], None]] = None,
) -> Path:
    """Run a trusted Blender script in a fresh output directory.

    :param timeout: Maximum execution time in seconds.
    :returns: Output directory pending media validation.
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

    work = output_root / ("blender-" + uuid4().hex)

    command = blender_render_command(
        executable,
        script,
        parameters,
        work,
        mode,
        frame,
        preview_frames=preview_frames,
        scale_percent=scale_percent,
    )

    work.mkdir()

    with TemporaryFile() as log:
        try:
            options = dict(
                cwd=script.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if progress is None:
                result = subprocess.run(command, **options)
            else:
                result = _monitored_render(command, progress=progress, **options)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Blender exceeded {timeout} seconds"
            ) from exc

        if result.returncode:
            log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
            detail = log.read(4096).decode(errors="replace").strip()
            raise RuntimeError(
                f"Blender failed ({result.returncode}): {detail}"
            )

    return work


def validate_blender_frames(
    output: Path,
    *,
    width: int,
    height: int,
    duration_frames: int,
    frame: Optional[int] = None,
    require_transparency: bool = False,
    preview_frames: Optional[tuple[int, ...]] = None,
) -> dict:
    """Validate Blender PNG frames against the requested canvas.

    :param frame: One-based frame for a single-frame preview.
    :returns: Verified frame count and observed alpha properties.
    """
    for value in (width, height, duration_frames):
        if type(value) is not int or value < 1:
            raise ValueError("Expected positive dimensions and duration")

    if frame is not None:
        if type(frame) is not int or not 1 <= frame <= duration_frames:
            raise ValueError("Preview frame outside scene duration")

    if preview_frames is not None:
        if frame is not None:
            raise ValueError("Choose frame or preview_frames")

        if not 1 <= len(preview_frames) <= 16:
            raise ValueError("Expected 1 to 16 preview frames")

        if any(
            type(i) is not int or not 1 <= i <= duration_frames
            for i in preview_frames
        ):
            raise ValueError("Preview frame outside scene duration")

        if len(set(preview_frames)) != len(preview_frames):
            raise ValueError("Duplicate preview frames")

    frames = output / "frames"

    if not frames.is_dir():
        raise FileNotFoundError(frames)

    if preview_frames is not None:
        indices = preview_frames
    elif frame is not None:
        indices = (frame,)
    else:
        indices = range(1, duration_frames + 1)

    expected = {f"frame_{i:06d}.png" for i in indices}
    actual = {
        path.name for path in frames.iterdir()
        if path.suffix.lower() == ".png"
    }

    missing = expected - actual
    if missing:
        raise ValueError(f"Missing frame: {min(missing)}")

    extra = actual - expected
    if extra:
        raise ValueError(f"Unexpected frame: {min(extra)}")

    transparent = False
    visible = False

    for name in sorted(expected):
        path = frames / name

        try:
            with Image.open(path, formats=("PNG",)) as image:
                if image.is_animated:
                    raise ValueError(f"Animated PNG: {name}")

                if image.size != (width, height):
                    raise ValueError(
                        f"Unexpected size in {name}: {image.size}"
                    )

                image.load()

                if require_transparency and image.mode != "RGBA":
                    raise ValueError(f"Missing RGBA channel: {name}")

                alpha = image.convert("RGBA").getchannel("A")
                low, high = alpha.getextrema()

                transparent |= low < 255
                visible |= high > 0

        except OSError as exc:
            raise ValueError(f"Unreadable frame: {name}") from exc

    if require_transparency and not transparent:
        raise ValueError("No transparency detected")

    if not visible:
        raise ValueError("All rendered frames are invisible")

    return {
        "width": width,
        "height": height,
        "frame_count": len(expected),
        "transparent": transparent,
        "visible": visible,
    }


_SCENE_PROBE = """
import bpy
import json

scene = bpy.context.scene
render = scene.render

data = {
    "engine_version": bpy.app.version_string,
    "absolute_assets": [p for p in bpy.utils.blend_paths(packed=False) if not p.startswith("//")],
    "filepath": bpy.data.filepath,
    "camera": scene.camera.name if scene.camera else None,
    "camera_type": scene.camera.type if scene.camera else None,
    "frame_start": scene.frame_start,
    "frame_end": scene.frame_end,
    "frame_step": scene.frame_step,
    "fps": render.fps,
    "fps_base": render.fps_base,
    "width": render.resolution_x * render.resolution_percentage // 100,
    "height": render.resolution_y * render.resolution_percentage // 100,
    "assets": sorted(set(bpy.utils.blend_paths(
        absolute=True, packed=False,
    ))),
}

print("CLIPFLOW_SCENE=" + json.dumps(data))
"""


def probe_blender_scene(
    executable: Path,
    scene: Path,
) -> dict:
    """Read scene metadata without rendering or saving the file."""
    scene = scene.resolve(strict=True)

    if scene.suffix.lower() != ".blend" or not scene.is_file():
        raise ValueError("Expected a Blender scene file")

    command = [
        *blender_command(executable),
        str(scene),
        "--python-expr",
        _SCENE_PROBE,
    ]

    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=True,
        creationflags=(
            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        ),
    )

    for line in result.stdout.splitlines():
        if line.startswith("CLIPFLOW_SCENE="):
            data = json.loads(line.split("=", 1)[1])

            if Path(data["filepath"]).resolve() != scene:
                raise RuntimeError("Unexpected Blender scene loaded")

            return data

    raise RuntimeError("Blender did not report scene metadata")


def validate_blender_scene(
    data: dict,
    *,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
) -> dict:
    """Validate a Blender scene against the requested frame grid."""
    if not data["camera"] or data["camera_type"] != "CAMERA":
        raise ValueError("Missing active camera")

    if (data["width"], data["height"]) != (width, height):
        raise ValueError("Unexpected Blender scene resolution")

    if data["frame_start"] != 1:
        raise ValueError("Expected Blender scene to start at frame 1")

    if data["frame_end"] != duration_frames:
        raise ValueError("Unexpected Blender scene duration")

    if data["frame_step"] != 1:
        raise ValueError("Expected consecutive Blender frames")

    if data["fps_base"] <= 0:
        raise ValueError("Invalid Blender FPS base")

    actual_fps = data["fps"] / data["fps_base"]

    if not math.isclose(
        actual_fps, float(fps), rel_tol=1e-7, abs_tol=1e-6,
    ):
        raise ValueError("Unexpected Blender frame rate")

    missing = [
        path for path in data["assets"]
        if not Path(path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing Blender asset: {missing[0]}"
        )

    return {
        "camera": data["camera"],
        "width": width,
        "height": height,
        "fps": str(fps),
        "duration_frames": duration_frames,
        "external_assets": data["assets"],
    }


def assemble_blender_video(
    output: Path,
    *,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
    require_transparency: bool = False,
    timeout: int = 300,
) -> Path:
    """Validate Blender frames and assemble a silent graphics layer."""
    movie, _ = _assemble_blender_video(
        output, width=width, height=height, fps=fps, duration_frames=duration_frames,
        require_transparency=require_transparency, timeout=timeout,
    )
    return movie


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

    :param timeout: Maximum Blender render time in seconds.
    :param assembly_timeout: Maximum FFmpeg time in seconds.
    :returns: Validated scene, video and external dependencies.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    for value in (width, height, duration_frames):
        if type(value) is not int or value < 1:
            raise ValueError("Expected positive dimensions and duration")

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

    :param frames: One-based scene frames in requested order.
    :param scale_percent: Percentage of the final canvas dimensions.
    :param timeout: Maximum execution time in seconds.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted Blender scripts")

    for value in (width, height, duration_frames):
        if type(value) is not int or value < 1:
            raise ValueError("Expected positive dimensions and duration")

    if type(scale_percent) is not int or not 1 <= scale_percent <= 100:
        raise ValueError("Expected preview scale from 1 to 100")

    if not 1 <= len(frames) <= 16:
        raise ValueError("Expected 1 to 16 preview frames")

    if any(
        type(i) is not int or not 1 <= i <= duration_frames
        for i in frames
    ):
        raise ValueError("Preview frame outside scene duration")

    if len(set(frames)) != len(frames):
        raise ValueError("Duplicate preview frames")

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
