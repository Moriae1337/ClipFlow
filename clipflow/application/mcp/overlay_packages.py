"""Publish editable overlay revisions and check out verified sources."""

import ast
import inspect
import json
import re
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from clipflow.application.editing.custom_vfx_library import canonical_source
from clipflow.application.editing.personal_effects import Tag
from clipflow.application.mcp import graphics_bundle
from clipflow.application.mcp.graphics_bundle import direct as _direct
from clipflow.application.mcp.graphics_sources import inspect_graphics_source
from clipflow.application.mcp.visual_labels import digest
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.compositing import BlendMode
from clipflow.contracts.custom_vfx import GenerateOverlay, VFXParams
from clipflow.contracts.graphics_source import GraphicsSource
from clipflow.infrastructure.asset_paths import asset_directory
from clipflow.infrastructure.json_io import digest_json
from clipflow.rendering.custom_overlay import render_overlay_draft


class _Labels(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=400)
    tags: list[Tag] = Field(max_length=16)
    blend_mode: BlendMode


def _validate_slug(slug):
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,59}", slug) or re.fullmatch(
        "con|prn|aux|nul|(?:com|lpt)[1-9]", slug
    ):
        raise ValueError("Use a portable lowercase overlay slug")


def _folder(ws, slug, personal):
    root = asset_directory("overlays") if personal else ws.root / "overlays"
    if root is None:
        raise ValueError("Configure a shared overlays directory before publishing")
    folder = _direct(root / "custom" / slug)
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def _read(path: Path) -> bytes:
    if not _direct(path).is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Expected a package file up to 1 MiB")
    return path.read_bytes()


def _revision(source: GraphicsSource, labels: _Labels) -> str:
    return digest_json([source.model_dump(mode="json"), labels.model_dump(mode="json")])[:24]


def _verify(movie: Path):
    """Validate local package bytes without importing any stored module."""
    source = GraphicsSource.model_validate_json(_read(movie.with_name(movie.name + ".graphics.json")))
    labels = _Labels.model_validate_json(_read(movie.with_name(movie.name + ".json")))
    if (
        source.engine != "python-overlay"
        or source.engine_version != "1"
        or source.entrypoint != "generator.py"
        or set(source.parameters) != {"controls", "settings_class", "function", "source_sha256"}
        or not isinstance(source.parameters["controls"], dict)
        or source.assets
        or source.id != movie.parent.parent.name
        or _revision(source, labels) != movie.parent.name
    ):
        raise ValueError("Invalid overlay package revision")
    script = _read(movie.parent / "generator.py")
    if sha256(script).hexdigest() != source.parameters.get("source_sha256"):
        raise ValueError("Overlay generator checksum mismatch")
    if digest(_direct(movie)) != source.output_sha256:
        raise ValueError("Overlay media checksum mismatch")
    return source, labels, script


def save_overlay_generator(
    workspace: str | Path,
    slug: str,
    *,
    source: str | Path,
    render: GenerateOverlay,
    params: VFXParams,
    width: int,
    height: int,
    fps: int | Fraction,
    frame_count: int,
    title: str,
    description: str,
    tags: list[str],
    blend_mode: BlendMode = "normal",
    personal: bool = False,
) -> str:
    """Snapshot a reviewed module and render an immutable silent MOV.

    :param source: One self-contained Python file in the workspace. Its entire text is saved.
    :param personal: Publish under the configured shared overlays root when explicitly requested.
    :returns: Portable media path accepted by catalog, audition and placement.
    """
    ws = Workspace(Path(workspace))
    _validate_slug(slug)
    labels = _Labels(title=title, description=description, tags=tags, blend_mode=blend_mode)
    module = ws.root / source
    if (
        not module.is_relative_to(ws.root)
        or not inspect.isfunction(render)
        or not isinstance(params, VFXParams)
    ):
        raise ValueError("Expected a workspace generator and VFXParams")
    script = canonical_source(_read(module))
    tree = ast.parse(script)
    for obj, node in ((render, ast.FunctionDef), (type(params), ast.ClassDef)):
        if (
            Path(inspect.getfile(obj)).resolve() != module
            or obj.__qualname__ != obj.__name__
            or not any(isinstance(n, node) and n.name == obj.__name__ for n in tree.body)
        ):
            raise ValueError("Generator and settings must be top-level definitions in the saved file")
    folder = _folder(ws, slug, personal)
    with TemporaryDirectory(dir=folder, prefix=".overlay-stage-") as tmp:
        stage = Path(tmp) / "revision"
        movie = render_overlay_draft(
            render,
            params,
            stage / "overlay.mov",
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
        )
        if canonical_source(_read(module)) != script:
            raise ValueError("Overlay module changed during rendering")
        settings = dict(
            controls=params.model_dump(mode="json"),
            function=render.__name__,
            settings_class=type(params).__name__,
            source_sha256=sha256(script).hexdigest(),
        )
        source_info = GraphicsSource(
            id=slug,
            revision=1,
            engine="python-overlay",
            engine_version="1",
            entrypoint="generator.py",
            parameters=settings,
            width=width,
            height=height,
            fps_num=fps.numerator,
            fps_den=fps.denominator,
            duration_frames=frame_count,
            alpha_mode="straight",
            output_sha256=digest(movie),
        )
        (stage / "generator.py").write_bytes(script)
        (stage / "overlay.mov.json").write_text(labels.model_dump_json(indent=2), encoding="utf8")
        (stage / "overlay.mov.graphics.json").write_text(
            source_info.model_dump_json(indent=2), encoding="utf8"
        )
        target = _direct(folder / _revision(source_info, labels))
        if not target.exists():
            stage.rename(target)
        _verify(target / "overlay.mov")
    prefix = "shared:overlays" if personal else "overlays"
    return f"{prefix}/custom/{slug}/{target.name}/overlay.mov"


def audition_controls(ws: Workspace, path: str) -> dict:
    """Summarize package metadata without executing code or copying scene assets."""
    if not re.fullmatch(r"(?:shared:)?overlays/custom/[a-z0-9_-]+/[0-9a-f]{24}/(?:title|overlay)\.mov", path):
        return {}
    try:
        movie = ws.visual_asset(path)
        if not path.startswith("shared:") and movie != ws.root / path:
            return {}
        raw = _read(movie.with_name(movie.name + ".graphics.json"))
        source = GraphicsSource.model_validate_json(raw)
        if movie.name == "title.mov":
            manifest = json.loads(_read(movie.parent / graphics_bundle.MANIFEST))
            if (source.engine not in ("blender", "hyperframes")
                    or digest_json(manifest)[:24] != movie.parent.name
                    or manifest["files"][graphics_bundle.SIDECAR]["sha256"] != sha256(raw).hexdigest()):
                return {}
            params = source.parameters
        else:
            labels = _Labels.model_validate_json(_read(movie.with_name("overlay.mov.json")))
            if source.engine != "python-overlay" or _revision(source, labels) != movie.parent.name:
                return {}
            params = source.parameters["controls"]
        if not isinstance(params, dict):
            return {}
        controls = {}
        for name, value in params.items():
            if len(controls) == 8:
                break
            if (len(name) <= 48 and name.isprintable() and not isinstance(value, (list, dict))
                    and len(str(value)) <= 96 and str(value).isprintable()):
                controls[name] = value
        result = dict(editable=source.engine, controls=controls, duration_frames=source.duration_frames,
                      fps=source.fps_num / source.fps_den, action="overlay_source")
        if len(controls) < len(params):
            result["more_controls"] = True
        return result
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        return {}


def checkout_overlay(ws: Workspace, path: str) -> dict:
    """Copy the verified source and parameters to a fresh project run without executing code."""
    if re.fullmatch(r"(?:shared:)?overlays/custom/[a-z0-9_-]+/[0-9a-f]{24}/title[.]mov", path):
        return _checkout_graphics(ws, path)
    if not re.fullmatch(r"(?:shared:)?overlays/custom/[a-z0-9_-]+/[0-9a-f]{24}/overlay\.mov", path):
        raise ValueError("Expected a custom overlay catalog path")
    movie = ws.visual_asset(path)
    source, labels, script = _verify(movie)
    folder = ws.create_run("overlay-" + uuid4().hex)
    info = dict(
        path=path,
        revision=movie.parent.name,
        blend_mode=labels.blend_mode,
        width=source.width,
        height=source.height,
        fps_num=source.fps_num,
        fps_den=source.fps_den,
        frame_count=source.duration_frames,
        **source.parameters,
    )
    (folder / "generator.py").write_bytes(script)
    (folder / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return dict(
        **info,
        source=(folder / "generator.py").relative_to(ws.root).as_posix(),
        settings=(folder / "settings.json").relative_to(ws.root).as_posix(),
        next="Review the copied module before use. Checksums verify identity, not safety. "
        "For trusted code use clipflow.sdk.render_overlay_draft(function, settings_class(**controls), "
        "new_mov, width=..., height=..., fps=Fraction(fps_num, fps_den), frame_count=...). "
        "Keep edits local unless publication was requested.",
    )


def save_graphics_overlay(
    workspace: str | Path, slug: str, *, media: str, title: str, description: str,
    tags: list[str], blend_mode: BlendMode = "normal", personal: bool = False,
) -> str:
    """Publish a rendered graphics revision without running Blender or HyperFrames.

    :param personal: Use the configured shared overlays root when explicitly requested.
    :returns: Catalog path. Repeated publication retains the original labels.
    """
    ws = Workspace(Path(workspace))
    _validate_slug(slug)
    labels = _Labels(title=title, description=description, tags=tags, blend_mode=blend_mode)
    movie = _direct(ws.root / media)
    if not movie.is_relative_to(ws.root) or movie.name != graphics_bundle.MOVIE:
        raise ValueError("Use a workspace title.mov from design_graphics.render")
    snapshot = graphics_bundle.inventory(movie.parent, legacy=True)
    folder = _folder(ws, slug, personal)
    target = _direct(folder / digest_json(snapshot)[:24])
    if not target.exists():
        with TemporaryDirectory(dir=folder, prefix=".overlay-stage-") as tmp:
            stage = Path(tmp) / "revision"
            graphics_bundle.copy_bundle(movie.parent, stage, snapshot)
            (stage / "title.mov.json").write_text(labels.model_dump_json(indent=2), encoding="utf8")
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if graphics_bundle.inventory(target) != snapshot:
        raise ValueError("Conflicting graphics revision")
    _Labels.model_validate_json(_read(target / "title.mov.json"))
    prefix = "shared:overlays" if personal else "overlays"
    return f"{prefix}/custom/{slug}/{target.name}/title.mov"


def _checkout_graphics(ws, path):
    movie = ws.visual_asset(path)
    if not path.startswith("shared:") and movie != ws.root / path:
        raise ValueError("Redirected graphics package")
    root = movie.parent
    snapshot = graphics_bundle.inventory(root)
    if digest_json(snapshot)[:24] != root.name:
        raise ValueError("Invalid graphics package identity")
    labels = _Labels.model_validate_json(_read(root / "title.mov.json"))
    folder = ws.create_run("graphics-" + uuid4().hex)
    target = folder / "revision"
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / "revision"
        graphics_bundle.copy_bundle(root, stage, snapshot)
        stage.rename(target)
    media = (target / graphics_bundle.MOVIE).relative_to(ws.root).as_posix()
    info = inspect_graphics_source(ws, media=media)
    return dict(
        path=path, revision=root.name, engine=snapshot["engine"], blend_mode=labels.blend_mode,
        media=media, entrypoint=info["entrypoint"], controls=info["source"]["parameters"],
        metadata=info["metadata"],
        next="Review local code and dependencies before rendering. Use design_graphics.revise "
             "with media for parameter changes or design_graphics.render for edited source.",
    )
