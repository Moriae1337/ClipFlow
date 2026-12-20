"""Fit graphics to a shot and render explicitly requested trusted variants."""

import os

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.application.mcp.graphics_revisions import (
    graphics_approval, prepare_graphics_rerender, render_graphics_revision,
)
from clipflow.application.mcp.overlay_packages import checkout_overlay
from clipflow.application.mcp.scene_trust import load_grants
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.effect_stack import EffectStack


class Adaptation(BaseModel):
    """Optional scene parameter changes and normalized canvas placement."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    parameters: dict = Field(default_factory=dict)
    scale: float = Field(default=0.72, gt=0, le=2)
    position: tuple[float, float] | None = None


def placement(source: list, options: Adaptation) -> EffectStack:
    """Prefer the quieter of two bands using sampled detail, brightness and motion."""
    if options.position is not None:
        x, y = options.position
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Use a normalized position within the frame.")
    else:
        frames = np.stack([source[i][..., :3].mean(axis=2) for i in (0, len(source) // 2, -1)])
        height, width = frames.shape[1:]

        def cost(center):
            band = frames[:, int((center - .15) * height):int((center + .15) * height),
                          width // 6:width - width // 6]
            return band.mean() * .1 + sum(np.abs(np.diff(band, axis=i)).mean() for i in range(3))

        x, y = .5, min((.74, .26), key=cost)
    transform = dict(scale=options.scale, offset_x=x - .5, offset_y=y - .5)
    return EffectStack(effects=[dict(kind="motion_tile", mode="transparent", transform=transform)])


def host_grants() -> tuple:
    """Load only the grants explicitly configured by the caller's host."""
    return load_grants(os.environ.get("CLIPFLOW_TRUSTED_SCENES", "[]"))


def render_variant(ws: Workspace, path: str, parameters: dict, grants: tuple) -> dict:
    """Publish one verified library revision without changing the saved template."""
    if not grants:
        raise PermissionError("No trusted scenes configured. Use design_graphics.revise with client approval.")
    copied = checkout_overlay(ws, path)
    if copied.get("engine") not in ("blender", "hyperframes"):
        raise ValueError("Expected a Blender or HyperFrames template.")
    if not parameters.keys() <= copied["controls"].keys():
        raise ValueError("Unknown graphics parameters")
    if (copied["controls"] | parameters) == copied["controls"]:
        return dict(media=copied["media"], status="unchanged")
    request = prepare_graphics_rerender(ws, media=copied["media"], parameters=parameters)
    blender = copied["engine"] == "blender"
    if blender:
        from clipflow.application.mcp.blender_revisions import blender_approval, run_blender_revision
        from clipflow.infrastructure.blender_path import blender_path

        fingerprint, allowed = blender_approval(ws, request, grants)
    else:
        from clipflow.infrastructure.graphics_paths import hyperframes_paths

        fingerprint, allowed = graphics_approval(
            ws, request["scene"], request["assets"], request["parameters"], "index.html", grants,
        )
    if not allowed:
        raise PermissionError("Scene or values outside host grant. Use design_graphics.revise with client approval.")
    if blender:
        result = run_blender_revision(ws, blender_path(), request, approved_fingerprint=fingerprint, trusted=True)
    else:
        node, cli = hyperframes_paths()
        result = render_graphics_revision(
            ws, node=node, cli=cli, trusted=True, approved_fingerprint=fingerprint, **request,
        )
    return dict(result, status="rendered")
