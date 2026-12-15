"""Inspect trusted native scenes and prepare independent Blender drafts."""

import shutil
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from clipflow.application.mcp.graphics_sources import _sha256, inspect_graphics_source
from clipflow.application.mcp.workspace import Workspace
from clipflow.infrastructure.json_io import digest_json
from clipflow.rendering.blender_scene import SCENE_RUNTIME, run_scene_operation


class BlenderChange(BaseModel):
    """Edit an exact object name. Use local coordinates, linear RGB and one-based frames."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    object: str = Field(min_length=1)
    frame: Optional[StrictInt] = Field(default=None, ge=1)
    location: Optional[tuple[float, float, float]] = None
    scale: Optional[tuple[float, float, float]] = None
    hide_render: Optional[StrictBool] = None
    text: Optional[str] = None
    extrusion: Optional[float] = Field(default=None, ge=0)
    bevel: Optional[float] = Field(default=None, ge=0)
    lens_mm: Optional[float] = Field(default=None, ge=1)
    energy: Optional[float] = Field(default=None, ge=0)
    color: Optional[tuple[float, float, float]] = None

    @model_validator(mode="after")
    def validate_change(self):
        if not self.model_dump(exclude_none=True).keys() - {"object", "frame"}:
            raise ValueError("Supply at least one change")
        if self.color and not all(0 <= v <= 1 for v in self.color):
            raise ValueError("Expected linear RGB values in [0, 1]")
        if self.text is not None and self.frame is not None:
            raise ValueError("Change text without a keyframe")
        return self


class BlenderAsset(BaseModel):
    """Import a workspace model, environment or base-color texture for one object."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["model", "environment", "texture"]
    path: str
    object: Optional[str] = None

    @model_validator(mode="after")
    def validate_asset(self):
        formats = {
            "model": {".blend", ".obj", ".fbx", ".glb", ".gltf"},
            "environment": {".hdr", ".exr"},
            "texture": {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr"},
        }
        if Path(self.path).suffix.lower() not in formats[self.kind]:
            raise ValueError(f"Unsupported {self.kind} file")
        if (self.kind == "texture") != bool(self.object):
            raise ValueError("Supply an object only for a texture")
        return self


def _file(ws: Workspace, name: str) -> Path:
    path = ws.contained(ws.root / name)
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def prepare_scene(
    ws: Workspace,
    *,
    blend=None,
    media=None,
    composition=None,
    plan=None,
    layer_id=None,
    changes=None,
    imports=None,
    **options,
) -> dict:
    """Resolve a .blend or the actual saved scene behind a graphics layer."""
    if blend is None:
        info = inspect_graphics_source(ws, media, composition, plan, layer_id)
        if info["source"]["engine"] != "blender" or "render/scene.blend" not in info["source"]["assets"]:
            raise ValueError("Expected a Blender graphics revision")
        blend = str(Path(info["media"]).parent / "render/scene.blend")
    elif any(v is not None for v in (media, composition, plan, layer_id)):
        raise ValueError("Supply blend alone or a graphics locator")
    path = _file(ws, blend)
    if path.suffix.lower() != ".blend":
        raise ValueError("Expected a .blend file")
    if not 1 <= options.get("limit", 16) <= 32 or options.get("offset", 0) < 0:
        raise ValueError("Expected limit 1–32 and a nonnegative offset")
    request = {"blend": str(path), **options}
    if changes is not None or imports is not None:
        if not changes and not imports:
            raise ValueError("Supply changes or imports")
        request["changes"] = [item.model_dump(mode="json", exclude_none=True) for item in changes or ()]
        request["imports"] = [
            {**item.model_dump(exclude_none=True), "path": str(_file(ws, item.path))}
            for item in imports or ()
        ]
    return request


def scene_fingerprint(ws: Workspace, request: dict) -> str:
    """Bind native scene approval to its inputs and the requested operations."""
    names = [request["blend"], *(item["path"] for item in request.get("imports", ()))]
    return digest_json([request, [_sha256(_file(ws, name)) for name in names]])


def execute_scene(ws: Workspace, executable: Path, request: dict, approved: str) -> dict:
    """Keep the original blend intact and publish a draft only after a successful edit."""
    if not approved or scene_fingerprint(ws, request) != approved:
        raise PermissionError("Scene inputs changed after confirmation")
    relative = Path(request["blend"]).relative_to(ws.root).as_posix()
    if "changes" not in request:
        return {"blend": relative, **run_scene_operation(executable, request)}
    run = ws.create_run("scene-" + uuid4().hex)
    target = run / "draft"
    with TemporaryDirectory(dir=run) as temp:
        draft = Path(temp) / "draft"
        draft.mkdir()
        saved = draft / "source.blend"
        report = run_scene_operation(executable, dict(request, save=str(saved)))
        if not saved.is_file() or not saved.stat().st_size or ws.contained(saved) != saved:
            raise RuntimeError("Missing or invalid edited scene")
        if scene_fingerprint(ws, request) != approved:
            raise ValueError("Scene inputs changed during editing")
        shutil.copyfile(SCENE_RUNTIME, draft / "scene.py")
        draft.rename(target)

    return draft_result(ws, target, relative, report)


def draft_result(ws: Workspace, target: Path, relative: str, report: dict) -> dict:
    """Describe an independent native copy and its compatible rendering commands."""
    folder = target.relative_to(ws.root).as_posix()
    fps = Fraction(report["fps"], 1) / Fraction(report["fps_base"]).limit_denominator(10000)
    args = dict(
        scene=folder,
        assets=["source.blend"],
        parameters={"changes": []},
        width=report["width"],
        height=report["height"],
        duration_frames=report["frame_end"],
    )
    result = {"original": relative, "blend": folder + "/source.blend", "inspection": report}
    blockers = {
        "missing_camera",
        "unsupported_frame_grid",
        "missing_external_files",
        "unsupported_frame_rate",
        "multiview_enabled",
        "render_border_enabled",
    }
    if not blockers.intersection(report["warnings"]):
        result["preview_args"] = dict(args, frames=report["suggested_frames"])
        result["render_args"] = dict(
            args,
            engine="blender",
            source_id=target.parent.name,
            fps_num=fps.numerator,
            fps_den=fps.denominator,
            require_transparency=report["transparent_film"],
        )
    return result
