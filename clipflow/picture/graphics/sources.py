"""Store editable graphics metadata beside local rendered media."""

import json
import os
from pathlib import Path, PureWindowsPath
from typing import NamedTuple

from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.files import file_digest, write_json_atomic
from clipflow.core.workspace import Workspace

MAX_METADATA_BYTES = 8 * 1024 * 1024


class GraphicsRevision(NamedTuple):
    """Verified source with workspace-relative entrypoint and metadata paths."""

    source: GraphicsSource
    entrypoint: str
    metadata: str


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


def _validate(ws: Workspace, output: Path, source: GraphicsSource) -> Path:
    """Return the resolved entrypoint after verifying dependencies and rendered media."""
    root = output.parent

    def dependency(name: str) -> Path:
        relative = PureWindowsPath(name)
        if not name.strip() or relative.anchor or ".." in relative.parts or ":" in name:
            raise ValueError(f"Expected a relative graphics path: {name}")

        path = ws.contained(root.joinpath(*relative.parts))
        if not path.is_relative_to(root):
            raise ValueError(f"Graphics dependency escapes its revision: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing graphics dependency: {name}")
        return path

    entrypoint = dependency(source.entrypoint)
    for name in source.assets:
        dependency(name)
    if file_digest(output) != source.output_sha256:
        raise ValueError("Rendered media SHA-256 does not match graphics metadata")
    return entrypoint


def save_graphics_source(ws: Workspace, media: str, source: GraphicsSource) -> str:
    """Save verified graphics metadata without overwriting a revision."""
    output, sidecar = _paths(ws, media)
    _validate(ws, output, source)

    payload = source.model_dump(mode="json")
    encoded = json.dumps(payload, indent=2, allow_nan=False).replace("\n", os.linesep).encode("utf-8")
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("Graphics metadata exceeds 8 MiB")

    write_json_atomic(sidecar, payload, overwrite=False)
    return sidecar.relative_to(ws.root).as_posix()


def load_graphics_revision(ws: Workspace, media: str) -> GraphicsRevision:
    """Load and verify the editable source of rendered media."""
    if not media:
        raise ValueError("Supply rendered media.")
    output, sidecar = _paths(ws, media)
    if not sidecar.is_file():
        raise FileNotFoundError(f"Graphics metadata not found: {sidecar.name}")
    if sidecar.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Graphics metadata exceeds 8 MiB")

    source = GraphicsSource.model_validate_json(sidecar.read_bytes())
    entrypoint = _validate(ws, output, source)
    return GraphicsRevision(source, entrypoint.relative_to(ws.root).as_posix(), sidecar.relative_to(ws.root).as_posix())
