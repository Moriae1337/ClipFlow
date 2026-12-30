"""Stage approved Blender scenes and publish immutable graphics revisions."""

import json
import shutil
from pathlib import Path, PureWindowsPath
from typing import Optional
from uuid import uuid4

from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.files import StagingDirectory, digest_json, file_digest, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.picture.blender.blender_checks import probe_blender_scene, validate_blender_scene
from clipflow.picture.blender.blender_render import (
    collect_finished_frames,
    preview_blender_graphics,
    render_blender_graphics,
)
from clipflow.picture.graphics.bundle import MOVIE, publish_render
from clipflow.picture.graphics.graphics_revisions import (
    copy_graphics_scene,
    graphics_approval,
    scene_assets,
    scene_folder,
)


def prepare_blender_preview(
    ws: Workspace, *, scene=None, width=None, height=None, duration_frames=None,
    frames=None, scale_percent=50, assets=None, parameters=None, require_transparency=False,
) -> dict:
    """Select preview frames from a local Blender scene."""
    if not scene.strip() or any(type(v) is not int or v < 1 for v in (width, height, duration_frames)):
        raise ValueError("Expected a scene and positive dimensions and duration")
    request = dict(scene=scene, assets=scene_assets(ws, scene, assets, "scene.py"), parameters=parameters or {},
                       width=width, height=height, duration_frames=duration_frames)
    if type(scale_percent) is not int or not 1 <= scale_percent <= 100 or min(width, height) * scale_percent < 100:
        raise ValueError("Invalid preview scale or dimensions")
    if frames is None:
        frames = sorted({1, (duration_frames + 1) // 2, duration_frames})
    if (not 1 <= len(frames) <= 16 or len(set(frames)) != len(frames)
            or any(type(i) is not int or not 1 <= i <= duration_frames for i in frames)):
        raise ValueError("Expected 1 to 16 distinct frames inside the scene")
    request.update(frames=tuple(frames), scale_percent=scale_percent, require_transparency=require_transparency)
    return request


def blender_fingerprint(ws: Workspace, request: dict) -> str:
    """Bind approval to the script, declared assets, parameters and render settings."""
    return blender_approval(ws, request, ())[0]


def blender_approval(ws: Workspace, request: dict, grants: tuple) -> tuple[str, bool]:
    """Check scene trust while retaining the full per-render fingerprint."""
    scene, assets = request["scene"], request["assets"]
    if len({PureWindowsPath(name) for name in ("scene.py", *assets)}) != len(assets) + 1:
        raise ValueError("List each asset once and omit scene.py")
    inputs, trusted = graphics_approval(ws, scene, assets, request["parameters"], "scene.py", grants)
    settings = {k: v for k, v in request.items() if k not in ("scene", "assets", "parameters", "fps")}
    return digest_json(["blender", inputs, str(request.get("fps")), settings]), trusted


def _local_file(ws: Workspace, root: Path, path: Path) -> Path:
    """Reject missing or redirected render outputs before publication."""
    resolved = ws.contained(path)
    if resolved != path or not resolved.is_relative_to(root) or not path.is_file():
        raise ValueError("Expected a local Blender output")
    return path


def run_blender_revision(
    ws: Workspace, executable: Path, request: dict, *, approved_fingerprint: str, trusted: bool = False,
) -> dict:
    """Execute only the staged inputs matching one confirmed request.

    Returns:
        Workspace-relative preview paths or a complete new MOV revision.
    """
    if trusted is not True or not approved_fingerprint:
        raise PermissionError("Blender requires confirmation")
    origin = scene_folder(ws, request["scene"])
    return _BlenderRun(ws, executable, request, approved_fingerprint).run(origin)



class _BlenderRun:
    """Render one approved request from a private copy of its scene.

    Attributes:
        final: The published folder; it appears only after every check has passed.
        bundle: The staged copy that Blender reads and that a render publishes.
    """

    def __init__(self, ws: Workspace, executable: Path, request: dict, approved: str):
        self.ws, self.executable, self.request, self.approved = ws, executable, request, approved
        self.grid = {key: request[key] for key in ("width", "height", "duration_frames")}

    def run(self, origin: Path) -> dict:
        """Stage the approved inputs and publish a preview or movie."""
        ws, request = self.ws, self.request
        run = ws.create_run("blender-" + uuid4().hex)
        preview = "frames" in request
        self.final = run / ("preview" if preview else f"v{request['revision']:03d}")
        with StagingDirectory(dir=run) as temp:
            self.work = Path(temp)
            self.bundle = self.work / "revision"
            self.scene = self.bundle / "scene"
            self.names = copy_graphics_scene(ws, origin, request["assets"], self.scene, "scene.py")
            self.params = self.bundle / "params.json"
            write_json_atomic(self.params, request["parameters"], overwrite=False)
            self._check_inputs()
            options = dict(executable=self.executable, script=self.scene / "scene.py", parameters=self.params,
                           output_root=self.bundle, trusted=True,
                           require_transparency=request["require_transparency"], **self.grid)
            return self._preview(options) if preview else self._render(options)

    def _check_inputs(self):
        staged = dict(self.request, scene=self._relative(self.scene), parameters=json.loads(self.params.read_bytes()))
        if blender_fingerprint(self.ws, staged) != self.approved:
            raise ValueError("Blender inputs changed after approval. Request approval again.")

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.ws.root).as_posix()

    def _preview(self, options: dict) -> dict:
        """Publish the requested still frames and the scene file when Blender saved one."""
        result = preview_blender_graphics(
            **options, frames=self.request["frames"], scale_percent=self.request["scale_percent"],
        )
        self._check_inputs()
        images = self.work / "preview"
        images.mkdir()
        paths = []
        for image in result.images:
            _local_file(self.ws, self.bundle, image).rename(images / image.name)
            paths.append(self._relative(self.final / image.name))
        checkpoint = result.directory / "scene.blend"
        extra = {}
        if checkpoint.exists():
            if not _local_file(self.ws, self.bundle, checkpoint).stat().st_size:
                raise ValueError("Empty Blender preview checkpoint")
            checkpoint.rename(images / "scene.blend")
            extra["blend"] = self._relative(self.final / "scene.blend")
        images.rename(self.final)
        return {
            "status": "preview", "engine": "blender", "frames": list(result.frames),
            "images": paths, "width": result.width, "height": result.height,
            "scale_percent": result.scale_percent, **extra,
        }

    def _render(self, options: dict) -> dict:
        """Publish the movie with its scene, metadata and render record as one revision."""
        ws, bundle, fps = self.ws, self.bundle, self.request["fps"]
        kept = self._kept_frames()
        reused = len(list(kept.iterdir())) if kept else 0
        try:
            result = render_blender_graphics(**options, fps=fps, kept=kept)
        except TimeoutError as error:
            count = self._save_unfinished()
            raise TimeoutError(f"{error}. ClipFlow kept {count} finished frames. "
                               "Repeat the same call to render only the rest.") from error
        except Exception:
            raise
        except BaseException:  # The client stopped waiting for the call.
            self._save_unfinished()
            raise
        self._check_inputs()
        render = bundle / "render"
        render.mkdir()
        _local_file(ws, bundle, result.scene).rename(render / "scene.blend")
        movie = _local_file(ws, bundle, result.movie).rename(bundle / MOVIE)
        # Keep generated PNGs out of the published revision.
        result.directory.rename(self.work / "intermediate")
        data = probe_blender_scene(self.executable, render / "scene.blend")
        report = validate_blender_scene(data, **self.grid, fps=fps)
        dependencies = self._dependencies(report.pop("external_assets"), data["absolute_assets"])
        source = GraphicsSource(
            id=self.request["source_id"], revision=self.request["revision"], engine="blender",
            engine_version=data["engine_version"], entrypoint="scene/scene.py",
            assets=(*self.names, "params.json", "render/scene.blend"), parameters=self.request["parameters"],
            **self.grid, fps_num=fps.numerator, fps_den=fps.denominator,
            alpha_mode="straight" if result.transparent else "opaque", output_sha256=file_digest(movie),
        )
        paths = publish_render(ws, bundle, self.final, source)
        external = [p for p in dependencies if not p.is_relative_to(bundle)]
        return {
            "status": "rendered", "engine": "blender", "revision": source.revision,
            **paths,
            "blend": self._relative(self.final / "render/scene.blend"),
            "external_dependencies": [p.name for p in external],
            **({"reused_frames": reused} if reused else {}),
            "validation": {**report, "timing_verified": True, "alpha_mode": source.alpha_mode,
                           "codec": "ffv1", "pixel_format": "bgra" if result.transparent else "bgr0"},
        }

    def _unfinished(self) -> Path:
        return self.ws.contained(self.ws.root / "output/mcp/blender-unfinished")

    def _save_unfinished(self) -> int:
        """Keep the finished frames of a stopped render for the same request, one render at a time."""
        folder = self._unfinished()
        shutil.rmtree(folder, ignore_errors=True)
        return sum(collect_finished_frames(work, folder / self.approved) for work in self.bundle.glob("blender-*"))

    def _kept_frames(self) -> Optional[Path]:
        """Resume a stopped render of the same request."""
        folder = self.work / "kept"
        unfinished = self._unfinished() / self.approved
        if unfinished.is_dir():
            unfinished.rename(folder)
            return folder
        return None

    def _dependencies(self, names: list, absolute: list) -> list[Path]:
        """Resolve the scene's asset files; ones in the private work folder would vanish with it."""
        found = [Path(name).resolve() for name in names]
        if (any(path.is_relative_to(self.work) and not path.is_relative_to(self.bundle) for path in found)
                or any(Path(path).resolve().is_relative_to(self.work) for path in absolute)):
            raise ValueError("Pack temporary Blender assets before saving the scene")
        return found
