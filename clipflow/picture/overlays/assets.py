"""Discover visual files and pin selected external media to a portable project."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from clipflow.core import project_folder
from clipflow.core.files import file_digest, publish_new
from clipflow.core.paths import asset_directory
from clipflow.core.workspace import STILL_SUFFIXES, VIDEO_SUFFIXES, VISUAL_ROOTS, Workspace
from clipflow.picture.graphics import labels as visual_labels

SUFFIXES = STILL_SUFFIXES | VIDEO_SUFFIXES


def roots(ws: Workspace, folders: list[str] | None = None):
    """Yield the chosen project folder before shared libraries, or only the folders named explicitly.

    Rows are `(folder, kind, prefix)`. A missing override never falls back to another disk.
    """
    if folders is not None and (not folders or any(not f.strip() for f in folders)):
        raise ValueError("Select at least one overlay folder")
    chosen = project_folder.current()
    names = folders if folders is not None else [
        *([chosen[0]] if chosen else []), *("shared:" + k for k in VISUAL_ROOTS)]
    for name in names:
        if name.startswith(project_folder.PREFIX):
            folder: Path | None
            root, folder = project_folder.resolve(name)
            if folder.is_dir():
                yield folder, "project", name.partition("/")[0]
            elif folders is not None:
                raise ValueError(f"Overlay folder not found: {name}")
            continue
        shared = name.startswith("shared:")
        if shared:
            kind = name[7:]
            if kind not in VISUAL_ROOTS:
                raise ValueError("Unknown shared visual library")
            try:
                folder = asset_directory(kind)
            except (OSError, ValueError):
                if folders is not None:
                    raise
                continue
        else:
            folder = ws.contained(ws.root / name)
            kind = "assets" if folder.is_relative_to(ws.root / "assets") else "overlays"
        if (
            not folder
            or not folder.is_dir()
            or folder.resolve() != folder
            or (not shared and folder != ws.root / name)
        ):
            if folders is not None:
                raise ValueError(f"Overlay folder not found: {name}")
            continue
        yield folder, kind, name.partition("/")[0] if shared else ""


def _read_record(file: Path, visited: set[Path] | None) -> dict:
    """Read a small JSON object, or return an empty one for anything unusable."""
    try:
        if file.is_symlink() or not file.is_file() or file.resolve() != file:
            return {}
        if visited is not None:
            visited.add(file)
        with file.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            return {}
        record = json.loads(data.decode("utf-8-sig"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _label(value, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) and value.isprintable() else ""


def pixabay_title(record: dict) -> str:
    """Build a short library name from the ordered Pixabay tags in `title`."""
    colors = {"blue", "cyan", "gold", "green", "orange", "pink", "purple", "red", "silver", "yellow"}
    generic = {"abstract", "animation", "background", "black", "loop", "overlay", "video", "wallpaper"}
    tags = _label(record.get("title"), 400).lower().split(",")
    words: list[str] = []
    color = ""
    for tag in tags:
        tag = tag.strip()
        if tag in colors:
            color = color or tag
        elif tag not in generic and len(words) < 2 and re.fullmatch(r"[\w -]{1,28}", tag):
            words.extend(tag.split())
    if words:
        return " ".join([color, *words[:3]]).strip().title()
    match = re.fullmatch(r"pixabay:(\d+)", str(record.get("asset_id")))
    return f"Pixabay {match[1]}" if match else "Pixabay Overlay"


def _editable_engine(path: Path, visited: set[Path] | None) -> str | None:
    """Name the engine that can render this asset again from its saved source."""
    if (
        path.name == "overlay.mov"
        and path.parent.parent.parent.name == "custom"
        and path.with_name("overlay.mov.graphics.json").is_file()
        and path.with_name("generator.py").is_file()
    ):
        return "python-overlay"
    if path.name == "title.mov" and _graphics_folder(path.parent):
        engine = _read_record(path.with_name("title.mov.graphics.json"), visited).get("engine")
        if engine in ("blender", "hyperframes") and (path.parent / "manifest.json").is_file():
            return engine
    return None


def _metadata(path: Path, visited: set[Path] | None) -> dict:
    """Read bounded search labels only. Metadata never controls paths or licensing."""
    info = _read_record(path.with_name(path.name + ".json"), visited)
    provider = _read_record(path.with_name("source.json"), visited) if path.name == "clip.mp4" else {}
    if provider.get("provider") != "pixabay":
        provider = {}
    tags = info.get("tags")
    if not isinstance(tags, list):
        tags = []
    tags = [_label(t, 48) for t in tags[:16]]
    description = " ".join(filter(None, [
        _label(info.get("description"), 400), _label(provider.get("title"), 400)
    ]))
    result: dict[str, Any] = {}
    if title := _label(info.get("title"), 100):
        result["title"] = title
    elif provider:
        result["title"] = _label(provider.get("display_title"), 100) or pixabay_title(provider)
    if description:
        result["description"] = description
    if any(tags):
        result["tags"] = [t for t in tags if t]
    if engine := _editable_engine(path, visited):
        result["editable"] = engine
        if isinstance(info.get("blend_mode"), str):
            result["blend_mode"] = _label(info["blend_mode"], 24)
    if provider:
        result["source_provider"] = "pixabay"
        result["license_verified"] = False
    return result


def _graphics_folder(folder):
    return (folder.parent.parent.name == "custom" and re.fullmatch("[0-9a-f]{24}", folder.name)
            and ((folder / "title.mov").is_file() or (folder / "manifest.json").is_file()))


def _origin(folder: Path, prefix: str) -> Path:
    """Return the folder a reference with this prefix starts from, also when only a subfolder is listed."""
    return project_folder.resolve(prefix)[0] if prefix.startswith(project_folder.PREFIX) else folder


def entries(
    ws: Workspace, folders: list[str] | None = None, *, visited: set[Path] | None = None, generated: bool = True
) -> list[dict]:
    """Use the same portable IDs, order and media types for desktop and MCP."""
    found = {}
    for folder, collection, prefix in roots(ws, folders):
        for base, dirs, files in os.walk(folder):
            parent = Path(base)
            if visited is not None:
                visited.add(parent)
            dirs[:] = [
                d for d in dirs
                if not d.startswith("." if collection == "project" else ".overlay-stage-") and (parent / d).resolve() == parent / d
            ]
            names = set(files)
            if _graphics_folder(parent):
                dirs.clear()
                files = [name for name in files if name == "title.mov"]
            for filename in files:
                path = parent / filename
                ext = path.suffix.lower()
                if ext not in SUFFIXES or path in found or not path.is_file() or path.resolve() != path:
                    continue
                relative = path.relative_to(_origin(folder, prefix) if prefix else ws.root).as_posix()
                if ":" in relative or "\\" in relative:
                    continue
                ref = f"{prefix}/{relative}" if prefix else relative
                group = collection
                if collection == "project":
                    group = "assets" if relative.startswith("assets/") else "overlays"
                kind = "image" if ext in STILL_SUFFIXES else "video"
                found[path] = dict(
                    provider="local",
                    asset_id=ref if prefix else "local:" + ref,
                    path=ref,
                    title=path.stem,
                    kind=kind,
                    license=None,
                    scope="shared" if prefix.startswith("shared:") else "project",
                    collection=group,
                )
                if filename + ".json" in names or (filename == "clip.mp4" and "source.json" in names):
                    found[path].update(_metadata(path, visited))
    if generated:
        visual_labels.enrich(ws,found,visited)
    return sorted(found.values(), key=lambda r: (r["path"].casefold(), r["path"]))


def still(path: Path):
    """Decode a single image with its EXIF orientation and transparency."""
    from PIL import Image, ImageOps

    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    with Image.open(path, formats=(formats[path.suffix.lower()],)) as image:
        if getattr(image, "is_animated", False):
            raise ValueError("Use a video for animated images.")
        alpha = "A" in image.getbands() or "transparency" in image.info
        return ImageOps.exif_transpose(image).convert("RGBA" if alpha else "RGB")


def materialize(ws: Workspace, reference: str, *, video: bool = True) -> Path:
    """Keep native project files in place and pin shared or converted media by content."""
    path = ws.visual_asset(reference, video=video)
    ext = path.suffix.lower()
    convert = ext in STILL_SUFFIXES - {".png"}
    if not convert and not reference.startswith(("shared:", project_folder.PREFIX)):
        return path
    folder = ws.root / ".clipflow-library" / "visual-media"
    if ws.contained(folder) != folder:
        raise ValueError("Redirected visual media store")
    folder.mkdir(parents=True, exist_ok=True)
    # A repeated video audition should not copy a large file for every blend mode.
    digest = None if convert else file_digest(path)
    if digest:
        existing = folder / (digest + ext)
        if existing.exists() and not existing.is_symlink() and ws.contained(existing) == existing:
            if file_digest(existing) != digest:
                raise ValueError("Modified visual media copy")
            return existing
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        staging = Path(temp.name)
    try:
        if convert:
            still(path).save(staging, format="PNG")
            ext = ".png"
        else:
            shutil.copyfile(path, staging)
        copied = file_digest(staging)
        if digest and digest != copied:
            raise ValueError("Shared visual media changed during import")
        digest = copied
        target = folder / (digest + ext)
        if ws.contained(target) != target or target.is_symlink():
            raise ValueError("Redirected visual media file")
        try:
            publish_new(staging, target)
        except FileExistsError:
            if file_digest(target) != digest:
                raise ValueError("Modified visual media copy") from None
        return target
    finally:
        staging.unlink(missing_ok=True)


def matches_labels(row: dict, words: list[str]) -> bool:
    """Match the same portable labels in desktop and MCP library filters."""
    text = " ".join([row["asset_id"], row["title"], row.get("description", ""), *row.get("tags", [])])
    labels = text.casefold()
    return all(word in labels for word in words)
