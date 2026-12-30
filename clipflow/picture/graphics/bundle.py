"""Snapshot declared Blender and HyperFrames inputs without executing scene code."""

import json
import shutil
from pathlib import Path, PureWindowsPath

from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.files import digest_json, direct, file_digest, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.sources import MAX_METADATA_BYTES, save_graphics_source

MANIFEST = "manifest.json"
MOVIE = "title.mov"
SIDECAR = MOVIE + ".graphics.json"
_ENTRY = {"blender": "scene/scene.py", "hyperframes": "scene/index.html"}


def _file(root, name):
    path = direct(root / name)
    if not path.is_file():
        raise ValueError(f"Missing graphics package file: {name}")
    return path


def _read(root, name):
    path = _file(root, name)
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Graphics metadata exceeds 8 MiB")
    return path.read_bytes()


def _names(source):
    if _ENTRY.get(source.engine) != source.entrypoint:
        raise ValueError("Expected a Blender or HyperFrames render")
    required = {"params.json"}
    if source.engine == "blender":
        required.add("render/scene.blend")
    if not required.issubset(source.assets):
        raise ValueError("Incomplete graphics revision")
    names = [MOVIE, SIDECAR, source.entrypoint, *source.assets]
    if len({name.casefold() for name in names}) != len(names):
        raise ValueError("Duplicate graphics package path")
    for name in source.assets:
        path = PureWindowsPath(name)
        if name in required:
            continue
        if (not name.startswith("scene/") or path.as_posix() != name or ":" in name
                or any(part == ".." or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                       for part in path.parts)):
            raise ValueError(f"Invalid graphics package path: {name}")
    return sorted(names)


def _snapshot(root):
    source = GraphicsSource.model_validate_json(_read(root, SIDECAR))
    names = _names(source)
    files = {}
    for name in names:
        path = _file(root, name)
        files[name] = {"size": path.stat().st_size, "sha256": file_digest(path)}
    if files[MOVIE]["sha256"] != source.output_sha256:
        raise ValueError("Graphics movie checksum mismatch")
    if digest_json(json.loads(_read(root, "params.json"))) != digest_json(source.parameters):
        raise ValueError("Graphics parameters differ from the rendered revision")
    return {"version": 1, "engine": source.engine, "files": files}


def record_render(root: Path) -> None:
    """Bind the original inputs to the finished render before publishing it."""
    write_json_atomic(root / MANIFEST, _snapshot(root), overwrite=False)


def publish_render(ws: Workspace, root: Path, final: Path, source: GraphicsSource) -> dict[str, str]:
    """Publish the complete revision only after verifying its movie and dependencies."""
    save_graphics_source(ws, (root / MOVIE).relative_to(ws.root).as_posix(), source)
    record_render(root)
    root.rename(final)
    return {
        "media": (final / MOVIE).relative_to(ws.root).as_posix(),
        "metadata": (final / SIDECAR).relative_to(ws.root).as_posix(),
    }


def inventory(root: Path) -> dict:
    """Rebuild the allowlist from the source, never from manifest paths."""
    snapshot = _snapshot(root)
    if digest_json(json.loads(_read(root, MANIFEST))) != digest_json(snapshot):
        raise ValueError("Graphics package checksum mismatch")
    return snapshot


def copy_bundle(root: Path, stage: Path, snapshot: dict) -> None:
    """Copy declared files and verify the staged bytes against the initial snapshot."""
    stage.mkdir()
    for name in snapshot["files"]:
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_file(root, name), target)
    write_json_atomic(stage / MANIFEST, snapshot, overwrite=False)
    inventory(stage)
