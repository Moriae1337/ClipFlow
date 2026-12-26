"""Keep reusable edit styles in the shared library: `style.md` with its videos, effects and sounds by reference."""

import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.files import StagingDirectory, direct, move_settled
from clipflow.core.paths import library_root
from clipflow.core.workspace import VIDEO_SUFFIXES, VISUAL_ROOTS, Workspace, shared_sfx_path
from clipflow.editing import components
from clipflow.picture.effects import personal
from clipflow.picture.effects.custom_recipes import list_custom, publish_visual
from clipflow.picture.effects.python.python_library import CustomVFXLibrary
from clipflow.picture.rendering.animation_video import probe_stream

_NAME = r"[^\W_][\w -]{0,58}[^\W_]"
_RESERVED = re.compile(r"con|prn|aux|nul|(?:com|lpt)\d", re.IGNORECASE)
# File names contain spaces, so a reference ends at its closing backtick.
_REFERENCE = re.compile(r"`((?:custom|python):[0-9a-f]{64}|(?:shared|project|motion|color|dsp):[^`\n]*)`")
_STYLE = "style.md"
# The original keeps its own container, the example is always rendered as MP4.
_VIDEOS = {"reference": VIDEO_SUFFIXES, "preview": {".mp4"}}
_PREVIOUS = ".previous"


class StyleName(BaseModel):
    """Open a saved style by name."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(pattern=f"^{_NAME}$")


class AllStyles(BaseModel):
    """List every saved style."""

    model_config = ConfigDict(extra="forbid")


class SaveStyle(StyleName):
    """Save style.md and share referenced local effects. Use backticks for custom:, shared:, motion:, color: and dsp: IDs."""

    style: str = Field(description="Workspace path of the Markdown instruction.")
    reference: Optional[str] = Field(default=None, description="Workspace path of the original video the style was made "
                                     "from. An update without it keeps the saved one.")
    preview: Optional[str] = Field(default=None, description="Workspace path of an MP4 example in this style, if made.")
    replace: bool = Field(default=False, description="Update a saved style. The previous version is kept.")


def _root() -> Path:
    root = library_root()
    if root is None:
        raise ValueError("Set CLIPFLOW_DATA_DIR or CLIPFLOW_LIBRARY_DIR to keep styles.")
    return direct(root / "styles")


def _folders() -> dict[str, Path]:
    """Map lowercase names to complete style folders, since Windows ignores case."""
    root = _root()
    if not root.is_dir():
        return {}
    return {p.name.lower(): p for p in sorted(root.iterdir()) if p.name[0] != "." and (p / _STYLE).is_file()}


def _video(folder: Path, kind: str) -> Optional[Path]:
    return next((p for suffix in sorted(_VIDEOS[kind]) if (p := folder / (kind + suffix)).is_file()), None)


def _input_video(ws: Workspace, name: str, kind: str) -> Path:
    path = ws.document(name, Path(name).suffix.lower(), 500)
    if path.suffix.lower() not in _VIDEOS[kind]:
        raise ValueError(f"Expected a {kind} video: {', '.join(sorted(_VIDEOS[kind]))}")
    probe_stream(path)
    return path


def _python_effects(ws: Workspace, personal_library: bool) -> dict[str, str]:
    """Map `python:` IDs to package names in the project or the shared library."""
    library, found = CustomVFXLibrary(ws.root), {}
    for slug in library.list_packages(personal=personal_library):
        try:
            found["python:" + library.metadata(slug, personal=personal_library)["revision"]] = slug
        except (OSError, ValueError):
            continue  # A damaged package cannot serve a style.
    return found


def _shared(ws: Workspace, reference: str) -> bool:
    """Tell whether another project finds this reference in the shared library."""
    kind, _, key = reference.partition(":")
    try:
        if kind in components.FOLDERS:
            return components.available(ws, reference, True)
        if kind == "custom":
            return bool(personal.read("vfx", key))
        if kind == "python":
            return reference in _python_effects(ws, True)
        if key.startswith("sfx/"):
            return shared_sfx_path(reference)[1].is_file()
        return key.partition("/")[0] in VISUAL_ROOTS and ws.visual_asset(reference).is_file()
    except (OSError, ValueError):
        return False


def _missing(ws: Workspace, text: str) -> list[str]:
    return [item for item in dict.fromkeys(_REFERENCE.findall(text)) if not _shared(ws, item)]


def _share_effects(ws: Workspace, name: str, missing: list[str]) -> list[str]:
    """Publish the project's own effects a style names, or nothing if any reference stays out of reach."""
    names = {row["id"]: row["name"] for row in list_custom(ws)["recipes"]}
    packages = _python_effects(ws, False)
    presets = {item for item in missing if item.partition(":")[0] in components.FOLDERS
               and components.available(ws, item, False)}
    if lost := [item for item in missing if item not in names and item not in packages and item not in presets]:
        raise ValueError("Other projects cannot find these references: " + ", ".join(lost)
                         + ". Use saved effects and shared: files, or describe the role in words.")
    for item in missing:
        if item in presets:
            components.publish(ws, item)
        elif item in names:
            publish_visual(ws, dict(recipe_id=item, description=f"{names[item][:300]}, from the {name} style"))
        else:
            CustomVFXLibrary(ws.root).publish(packages[item], revision=item.partition(":")[2])
    return missing


def _summary(text: str) -> str:
    """Return the first plain line, which says what the viewer should feel."""
    lines = (line.strip() for line in text.splitlines())
    return next((line for line in lines if line and line[0] not in "#-|`>"), "")[:300]


def save_style(ws: Workspace, request: SaveStyle) -> dict:
    """Store an instruction and its videos, sharing the effects it names.

    Raises:
        ValueError: If a reference is unavailable to other projects or the name is taken without `replace`.
    """
    if _RESERVED.fullmatch(request.name):
        raise ValueError("Choose another style name.")
    text = ws.document(request.style, ".md", 1).read_text(encoding="utf-8-sig")
    if not _summary(text):
        raise ValueError("Start the style with a sentence about what the viewer should feel.")
    given = {"reference": request.reference, "preview": request.preview}
    videos = {kind: _input_video(ws, name, kind) for kind, name in given.items() if name}
    existing = _folders().get(request.name.lower())
    if existing and not request.replace:
        raise ValueError(f"Style {existing.name} exists. Pass replace=true to update it or choose another name.")
    if existing and "reference" not in videos and (original := _video(existing, "reference")):
        videos["reference"] = original
    published = _share_effects(ws, request.name, _missing(ws, text))
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    folder = direct(root / request.name)
    with StagingDirectory(prefix=".pending-", dir=root) as tmp:
        stage = Path(tmp) / "style"
        stage.mkdir()
        (stage / _STYLE).write_text(text, encoding="utf-8", newline="\n")
        for kind, video in videos.items():
            shutil.copyfile(video, stage / (kind + video.suffix.lower()))
        if existing:
            kept = root / _PREVIOUS / f"{existing.name}-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**6:06d}"
            kept.parent.mkdir(exist_ok=True)
            move_settled(os.rename, existing, kept)
        try:
            move_settled(os.rename, stage, folder)
        except OSError:
            if existing:
                move_settled(os.rename, kept, existing)
            raise
    return dict(name=folder.name, path=str(folder), videos=sorted(videos), shared_effects=published,
                **({"previous": str(kept)} if existing else {}))


def list_styles(ws: Workspace, request: AllStyles) -> dict:
    """List saved styles with the first line of each instruction."""
    rows = []
    for folder in _folders().values():
        text = (folder / _STYLE).read_text(encoding="utf-8-sig")
        rows.append(dict(name=folder.name, summary=_summary(text), videos=[kind for kind in _VIDEOS if _video(folder, kind)]))
    return {"styles": rows}


def _working_copy(ws: Workspace, name: str, source: Path) -> str:
    """Copy a style video into the workspace, where the viewing tools can open it."""
    copy = ws.direct(ws.root / "output" / "mcp" / "styles" / name / source.name)
    stat = source.stat()
    if not copy.is_file() or (copy.stat().st_size, copy.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        copy.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(prefix=".pending-", dir=copy.parent) as tmp:
            staged = shutil.copy2(source, Path(tmp) / source.name)
            move_settled(os.replace, staged, copy)
    return copy.relative_to(ws.root).as_posix()


def open_style(ws: Workspace, request: StyleName) -> dict:
    """Return the instruction, its videos copied into the workspace for viewing, and lost references."""
    folder = _folders().get(request.name.lower())
    if folder is None:
        names = ", ".join(f.name for f in _folders().values()) or "none"
        raise ValueError(f"Style {request.name} not found. Saved styles: {names}")
    text = (folder / _STYLE).read_text(encoding="utf-8-sig")
    result: dict[str, Any] = dict(name=folder.name, instruction=text, path=str(folder))
    for kind in _VIDEOS:
        if source := _video(folder, kind):
            result[kind] = _working_copy(ws, folder.name, source)
    if missing := _missing(ws, text):
        result["missing"] = missing
        result["note"] = "Rebuild missing effects from their description and tell the user."
    for ref in dict.fromkeys(_REFERENCE.findall(text)):
        if ref.partition(":")[0] in components.FOLDERS and ref not in missing:
            item = components.open_component(ws, components.Component(ref=ref), shared=True)
            result.setdefault("components", []).append(item)
    return result


# What each action of the tool expects and runs.
STYLE_ACTIONS: dict[str, tuple[type[BaseModel], Callable]] = {
    "styles": (AllStyles, list_styles), "style": (StyleName, open_style), "save_style": (SaveStyle, save_style),
    "save_component": (components.SaveComponent, components.save_component),
    "publish_component": (components.PublishComponent, components.publish_component),
    "components": (components.ListComponents, components.list_components),
    "component": (components.Component, components.open_component),
}
