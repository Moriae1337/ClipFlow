"""Store editable graphics metadata beside local rendered media."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
from typing import Optional

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.graphics_source import GraphicsSource
from clipflow.contracts.layer import VisualLayer
from clipflow.infrastructure.json_io import write_json_atomic

_MAX_BYTES = 8 * 1024 * 1024


def _paths(ws: Workspace, media: str) -> tuple[Path, Path]:
    """Resolve local rendered media and its adjacent metadata."""
    if Path(media).suffix.lower() == ".png":
        output = ws.contained(ws.root / media)
        if not output.is_file():
            raise FileNotFoundError(media)
    else:
        output = ws.video(media, allow_generated=True)

    sidecar = output.with_name(output.name + ".graphics.json")
    if sidecar.is_symlink():
        raise ValueError("Graphics metadata cannot be a symlink")
    return output, ws.contained(sidecar)


def _sha256(path: Path) -> str:
    """Hash the complete rendered file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate(ws: Workspace, output: Path, source: GraphicsSource) -> None:
    """Verify local dependencies and rendered media identity."""
    root = output.parent
    for name in (source.entrypoint, *source.assets):
        relative = PureWindowsPath(name)
        if not name.strip() or relative.anchor or ".." in relative.parts or ":" in name:
            raise ValueError(f"Expected a relative graphics path: {name}")

        path = ws.contained(root.joinpath(*relative.parts))
        if not path.is_relative_to(root):
            raise ValueError(f"Graphics dependency escapes its revision: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing graphics dependency: {name}")

    if _sha256(output) != source.output_sha256:
        raise ValueError("Rendered media SHA-256 does not match graphics metadata")


def save_graphics_source(ws: Workspace, media: str, source: GraphicsSource) -> str:
    """Save verified graphics metadata without overwriting a revision."""
    output, sidecar = _paths(ws, media)
    _validate(ws, output, source)

    payload = source.model_dump(mode="json")
    encoded = json.dumps(payload, indent=2, allow_nan=False).replace("\n", os.linesep).encode("utf-8")
    if len(encoded) > _MAX_BYTES:
        raise ValueError("Graphics metadata exceeds 8 MiB")

    write_json_atomic(sidecar, payload, overwrite=False)
    return sidecar.relative_to(ws.root).as_posix()


def load_graphics_source(ws: Workspace, media: str) -> GraphicsSource:
    """Load and verify the editable source of rendered media."""
    output, sidecar = _paths(ws, media)
    if not sidecar.is_file():
        raise FileNotFoundError(f"Graphics metadata not found: {sidecar.name}")
    if sidecar.stat().st_size > _MAX_BYTES:
        raise ValueError("Graphics metadata exceeds 8 MiB")

    source = GraphicsSource.model_validate_json(sidecar.read_bytes())
    _validate(ws, output, source)
    return source


def _layer_media(layers: tuple[VisualLayer, ...], layer_id: str) -> str:
    """Resolve a unique file-backed layer at any nesting depth."""

    def walk(items):
        for layer in items:
            yield layer
            yield from walk(layer.children)

    matches = [layer for layer in walk(layers) if layer.id == layer_id]
    if not matches:
        raise ValueError(f"Unknown layer ID: {layer_id}")
    if len(matches) > 1:
        raise ValueError(f"Duplicate layer ID: {layer_id}")

    layer = matches[0]
    if layer.id == "base":
        raise ValueError("Base is not a graphics layer")
    if layer.children or layer.adjustment:
        raise ValueError("Virtual layers have no graphics source")
    return layer.source_id


def inspect_graphics_source(
    ws: Workspace,
    media: Optional[str] = None,
    composition: Optional[str] = None,
    plan: Optional[str] = None,
    layer_id: Optional[str] = None,
) -> dict:
    """Inspect graphics by media path or project layer ID."""
    targets = (media, composition, plan)
    if sum(value is not None for value in targets) != 1:
        raise ValueError("Supply exactly one of media, composition or plan")

    if media is not None:
        if layer_id is not None:
            raise ValueError("Do not supply layer_id with media")
    else:
        if not layer_id or not layer_id.strip():
            raise ValueError("Supply a layer_id")
        if composition is not None:
            from clipflow.application.mcp.overlay_layers import load_composition_plan

            document = load_composition_plan(ws, composition)
        else:
            from clipflow.application.editing.project import load_project_plan

            document = load_project_plan(ws, plan)
        media = _layer_media(document.layers, layer_id)

    output, sidecar = _paths(ws, media)
    source = load_graphics_source(ws, media)
    entrypoint = ws.contained(output.parent.joinpath(*PureWindowsPath(source.entrypoint).parts))
    result = {
        "media": output.relative_to(ws.root).as_posix(),
        "metadata": sidecar.relative_to(ws.root).as_posix(),
        "entrypoint": entrypoint.relative_to(ws.root).as_posix(),
        "media_hash_verified": True,
        "dependencies_present": True,
        "source": source.model_dump(mode="json"),
    }
    if layer_id is not None:
        result["layer_id"] = layer_id
    return result
