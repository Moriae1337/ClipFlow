"""Stage approved Blender scenes and publish immutable graphics revisions."""

import json
import shutil
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Callable, Optional
from uuid import uuid4

from clipflow.application.mcp.graphics_revisions import copy_graphics_scene, graphics_fingerprint
from clipflow.application.mcp.graphics_sources import _sha256, save_graphics_source
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.graphics_source import GraphicsSource
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.rendering.blender import (
    preview_blender_graphics,
    probe_blender_scene,
    render_blender_graphics,
    validate_blender_scene,
)


def blender_fingerprint(ws: Workspace, request: dict) -> str:
    """Bind approval to the script, declared assets, parameters and render settings."""
    scene, assets = request["scene"], request["assets"]
    if len({PureWindowsPath(name) for name in ("scene.py", *assets)}) != len(assets) + 1:
        raise ValueError("List each asset once and omit scene.py")
    inputs = graphics_fingerprint(ws, scene, assets, request["parameters"], "scene.py")
    settings = {k: v for k, v in request.items() if k not in ("scene", "assets", "parameters", "fps")}
    return digest_json(["blender", inputs, str(request.get("fps")), settings])


def _local_file(ws: Workspace, root: Path, path: Path) -> Path:
    """Reject missing or redirected render outputs before publication."""
    resolved = ws.contained(path)
    if resolved != path or not resolved.is_relative_to(root) or not path.is_file():
        raise ValueError("Expected a local Blender output")
    return path


def run_blender_revision(
    ws: Workspace, executable: Path, request: dict, *, approved_fingerprint: str, trusted: bool = False,
    progress: Optional[Callable[[int], None]] = None,
) -> dict:
    """Execute only the staged inputs matching one confirmed request.

    :returns: Workspace-relative preview paths or a complete new MOV revision.
    """
    if trusted is not True or not approved_fingerprint:
        raise PermissionError("Blender requires confirmation")
    origin = ws.contained(ws.root / request["scene"])
    if origin == ws.root or not origin.is_dir():
        raise ValueError("Expected a dedicated scene directory")
    run = ws.create_run("blender-" + uuid4().hex)
    preview = "frames" in request
    final = run / ("preview" if preview else f"v{request['revision']:03d}")
    with TemporaryDirectory(dir=run) as temp:
        work = Path(temp)
        bundle = work / "revision"
        scene = bundle / "scene"
        names = copy_graphics_scene(ws, origin, request["assets"], scene, "scene.py")
        params = bundle / "params.json"
        write_json_atomic(params, request["parameters"], overwrite=False)

        def check_inputs():
            staged = dict(request, scene=scene.relative_to(ws.root).as_posix(),
                          parameters=json.loads(params.read_bytes()))
            if blender_fingerprint(ws, staged) != approved_fingerprint:
                raise ValueError("Blender inputs changed after approval. Request approval again.")

        check_inputs()
        grid = {key: request[key] for key in ("width", "height", "duration_frames")}
        options = dict(executable=executable, script=scene / "scene.py", parameters=params,
                       output_root=bundle, trusted=True, require_transparency=request["require_transparency"],
                       progress=progress)
        if preview:
            result = preview_blender_graphics(
                **options, **grid, frames=request["frames"], scale_percent=request["scale_percent"],
            )
            images = work / "preview"
            images.mkdir()
            paths = []
            for image in result.images:
                _local_file(ws, bundle, image).rename(images / image.name)
                paths.append((final / image.name).relative_to(ws.root).as_posix())
            if progress:
                progress(len(paths))
            images.rename(final)
            return {
                "status": "preview", "engine": "blender", "frames": list(result.frames),
                "images": paths, "width": result.width, "height": result.height,
                "scale_percent": result.scale_percent,
            }

        fps = request["fps"]
        result = render_blender_graphics(**options, **grid, fps=fps)
        check_inputs()
        render = bundle / "render"
        render.mkdir()
        _local_file(ws, bundle, result.scene).rename(render / "scene.blend")
        movie = _local_file(ws, bundle, result.movie).rename(bundle / "title.mov")
        # Keep generated PNGs out of the published revision.
        result.directory.rename(work / "intermediate")
        data = probe_blender_scene(executable, render / "scene.blend")
        report = validate_blender_scene(data, **grid, fps=fps)
        dependencies = [Path(name).resolve() for name in report.pop("external_assets")]
        if (any(path.is_relative_to(work) and not path.is_relative_to(bundle) for path in dependencies)
                or any(Path(path).resolve().is_relative_to(work) for path in data["absolute_assets"])):
            raise ValueError("Pack temporary Blender assets before saving the scene")
        source = GraphicsSource(
            id=request["source_id"], revision=request["revision"], engine="blender",
            engine_version=data["engine_version"], entrypoint="scene/scene.py",
            assets=(*names, "params.json", "render/scene.blend"), parameters=request["parameters"],
            **grid, fps_num=fps.numerator, fps_den=fps.denominator,
            alpha_mode="straight" if result.transparent else "opaque", output_sha256=_sha256(movie),
        )
        save_graphics_source(ws, movie.relative_to(ws.root).as_posix(), source)
        if progress:
            progress(request["duration_frames"])
        bundle.rename(final)
    root = final.relative_to(ws.root)
    return {
        "status": "rendered", "engine": "blender", "revision": source.revision,
        "media": (root / "title.mov").as_posix(),
        "metadata": (root / "title.mov.graphics.json").as_posix(),
        "blend": (root / "render/scene.blend").as_posix(),
        "external_dependencies": [p.name for p in dependencies if not p.is_relative_to(bundle)],
        "validation": {**report, "timing_verified": True, "alpha_mode": source.alpha_mode,
                       "codec": "qtrle", "pixel_format": "argb"},
    }
