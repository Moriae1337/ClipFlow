"""Review and execute a workspace Blender request with explicit approval."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from clipflow.core import graphics_trust
from clipflow.core.workspace import Workspace
from clipflow.picture.blender.blender_revisions import (
    blender_fingerprint,
    prepare_blender_preview,
    run_blender_revision,
)
from clipflow.picture.blender.executable import blender_path
from clipflow.picture.blender.scenes import prepare_scene, scene_fingerprint
from clipflow.picture.blender.session import LiveSession, LiveStep


class SceneRequest(BaseModel):
    """Declare the script directory and every staged input."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    scene: str = Field(pattern=r"\S")
    assets: list[str] = Field(default_factory=list)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_frames: int = Field(gt=0)
    require_transparency: bool = False


class PreviewRequest(SceneRequest):
    """Select one-based Blender frames."""

    frames: Optional[list[int]] = None
    scale_percent: int = 50


class RenderRequest(SceneRequest):
    """Publish a new editable movie at an exact frame rate."""

    source_id: str = Field(pattern=r"\S")
    fps_num: int = Field(gt=0)
    fps_den: int = Field(default=1, gt=0)
    require_transparency: bool = True


def _prepare(ws: Workspace, action: str, data: bytes) -> dict:
    if action == "preview":
        return prepare_blender_preview(ws, **PreviewRequest.model_validate_json(data).model_dump())
    request = RenderRequest.model_validate_json(data).model_dump()
    fps = Fraction(request.pop("fps_num"), request.pop("fps_den"))
    if not 1 <= fps <= 240:
        raise ValueError("Expected a frame rate from 1 to 240")
    return dict(request, engine="blender", revision=1, fps=fps)


class LiveRequest(BaseModel):
    """Bind a reviewed sequence of operations to one native scene."""

    model_config = ConfigDict(extra="forbid")
    blend: str
    steps: list[LiveStep] = Field(min_length=1, max_length=32)


def _live(ws, request, fingerprint, require_trust):
    session = LiveSession(ws)
    try:
        opened = session.open(request, fingerprint, require_trust=require_trust)
        results = [session.run(opened["session_id"], LiveStep.model_validate(step))
                   for step in request["steps"]]
        return dict(status="completed", results=results)
    finally:
        session.close()


def handle_blender(args) -> int:
    """Return 2 for pending approval, 1 for errors and 0 for completed work."""
    try:
        ws = Workspace(Path.cwd())
        data = ws.contained(ws.root / args.request).read_bytes()
        if args.action == "live":
            batch = LiveRequest.model_validate_json(data)
            request = prepare_scene(ws, blend=batch.blend)
            request["steps"] = batch.model_dump(mode="json", exclude_unset=True)["steps"]
            fingerprint = scene_fingerprint(ws, request)
        else:
            request = _prepare(ws, args.action, data)
            fingerprint = blender_fingerprint(ws, request)
        trusted_live = args.action == "live" and args.approve_sha256 is None and graphics_trust.allowed(ws.root)
        if not trusted_live and args.approve_sha256 != fingerprint:
            print(json.dumps({
                "status": "confirmation_required", "action": args.action,
                "reason": "missing_approval" if args.approve_sha256 is None else "digest_mismatch",
                "sha256": fingerprint, "request": request,
                "warning": "Blender runs unsandboxed Python with file and network access.",
            }, default=str))
            return 2
        if args.action == "live":
            result = _live(ws, request, fingerprint, trusted_live)
        else:
            result = run_blender_revision(
                ws, blender_path(), request, approved_fingerprint=fingerprint, trusted=True,
            )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
    print(json.dumps(result))
    return 0
