"""Publish editable overlay revisions and check out verified sources."""

import ast
import inspect
import json
import re
import shutil
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.core.contracts.effects.custom_vfx import GenerateOverlay, VFXParams
from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.files import StagingDirectory, digest_json, direct, file_digest
from clipflow.core.project_folder import REFERENCE, save_location
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.personal import Tag
from clipflow.picture.effects.python.python_library import canonical_source
from clipflow.picture.graphics import bundle as graphics_bundle
from clipflow.picture.graphics.sources import load_graphics_revision
from clipflow.picture.overlays.generator import render_overlay_draft

_CUSTOM = re.compile(
    rf"(?:(?:shared:|\.clipflow-library/)?overlays|{REFERENCE})"
    r"/custom/[a-z0-9_-]+/[0-9a-f]{24}/(title|overlay|graphic)\.mov"
)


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
    root, prefix = save_location(ws.root, "overlays", personal)
    folder = direct(root / "custom" / slug)
    folder.mkdir(exist_ok=True, parents=True)
    return folder, prefix


def _read(path: Path) -> bytes:
    if not direct(path).is_file() or path.stat().st_size > 1024 * 1024:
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
    if file_digest(direct(movie)) != source.output_sha256:
        raise ValueError("Overlay media checksum mismatch")
    return source, labels, script


def _package(folder, movie):
    """Validate a revision and return its title, identity and allowed files."""
    if movie == "clip.mp4":
        record = json.loads(_read(folder / "source.json"))
        key, quality = folder.name.split("-")
        if (not key.isdecimal() or quality not in {"tiny", "small", "medium", "large"}
                or record["asset_id"] != f"pixabay:{key}" or record["quality"] != quality
                or not isinstance(record.get("display_title"), str) or not record["display_title"].strip()
                or record["sha256"] != file_digest(direct(folder / movie))):
            raise ValueError("Invalid Pixabay package")
        return record["display_title"], digest_json(record), [movie, "source.json"]
    _validate_slug(folder.parent.name)
    if movie == "graphic.mov":
        labels = _Labels.model_validate_json(_read(folder / "graphic.mov.json"))
        identity = file_digest(direct(folder / movie))
        if identity[:24] != folder.name:
            raise ValueError("Overlay media checksum mismatch")
        return labels.title, digest_json([identity, labels.model_dump(mode="json")]), [movie, movie + ".json"]
    if movie == "overlay.mov":
        _, labels, _ = _verify(folder / movie)
        return labels.title, folder.name, [movie, movie + ".json", movie + ".graphics.json", "generator.py"]
    snapshot = graphics_bundle.inventory(folder)
    if digest_json(snapshot)[:24] != folder.name:
        raise ValueError("Invalid graphics revision")
    labels = _Labels.model_validate_json(_read(folder / "title.mov.json"))
    return labels.title, digest_json([snapshot, labels.model_dump(mode="json")]), snapshot


def project_overlay(ws: Workspace, relative: Path, *, publish_revision=None) -> tuple[str, str]:
    """Inspect or copy a project package without executing its generator."""
    root, _ = save_location(ws.root, "overlays")
    if (relative.is_absolute() or ".." in relative.parts
            or not re.fullmatch(r"pixabay/\d+-[a-z]+/clip\.mp4|custom/[\w-]+/[a-f0-9]{24}/(overlay|title|graphic)\.mov",
                                relative.as_posix())):
        raise ValueError("Expected a project overlay package")
    folder = direct(root / relative.parent)
    target = direct(save_location(ws.root, "overlays", True)[0] / relative.parent)
    if target.exists():
        raise FileExistsError("Overlay revision already in Library")
    title, identity, files = _package(folder, relative.name)
    if publish_revision is not None:
        if identity != publish_revision:
            raise ValueError("Overlay changed since review")
        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent, prefix=".overlay-stage-") as tmp:
            stage = Path(tmp) / folder.parent.name / folder.name
            stage.parent.mkdir()
            if isinstance(files, dict):
                graphics_bundle.copy_bundle(folder, stage, files)
                files = ["title.mov.json"]
            else:
                stage.mkdir()
            for name in files:
                shutil.copyfile(direct(folder / name), stage / name)
            if _package(stage, relative.name)[1] != identity:
                raise ValueError("Overlay changed during publication")
            stage.rename(target)
    return title, identity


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

    Args:
        source: One self-contained Python file in the workspace. Its entire text is saved.
        personal: Publish to the shared overlays even when the user chose a project folder.

    Returns:
        Portable media path accepted by catalog, audition and placement.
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
    folder, prefix = _folder(ws, slug, personal)
    with StagingDirectory(dir=folder, prefix=".overlay-stage-") as tmp:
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
        settings: dict[str, Any] = dict(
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
            output_sha256=file_digest(movie),
        )
        (stage / "generator.py").write_bytes(script)
        (stage / "overlay.mov.json").write_text(labels.model_dump_json(indent=2), encoding="utf8")
        (stage / "overlay.mov.graphics.json").write_text(
            source_info.model_dump_json(indent=2), encoding="utf8"
        )
        target = direct(folder / _revision(source_info, labels))
        if not target.exists():
            stage.rename(target)
        _verify(target / "overlay.mov")
    return f"{prefix}/custom/{slug}/{target.name}/overlay.mov"


def audition_controls(ws: Workspace, path: str) -> dict:
    """Summarize package metadata without executing code or copying scene assets."""
    match = _CUSTOM.fullmatch(path)
    if not match or match[1] == "graphic":
        return {}
    try:
        movie = ws.visual_asset(path)
        if ":" not in path and movie != ws.root / path:
            return {}
        raw = _read(movie.with_name(movie.name + ".graphics.json"))
        source = GraphicsSource.model_validate_json(raw)
        if movie.name == "title.mov":
            manifest = json.loads(_read(movie.parent / graphics_bundle.MANIFEST))
            if (source.engine not in ("blender", "hyperframes")
                    or digest_json(manifest)[:24] != movie.parent.name
                    or manifest["files"][graphics_bundle.SIDECAR]["sha256"] != sha256(raw).hexdigest()):
                return {}
            params: Any = source.parameters
        else:
            labels = _Labels.model_validate_json(_read(movie.with_name("overlay.mov.json")))
            if source.engine != "python-overlay" or _revision(source, labels) != movie.parent.name:
                return {}
            params = source.parameters["controls"]
        if not isinstance(params, dict):
            return {}
        controls: dict[str, Any] = {}
        for name, value in params.items():
            if len(controls) == 8:
                break
            if (len(name) <= 48 and name.isprintable() and not isinstance(value, (list, dict))
                    and len(str(value)) <= 96 and str(value).isprintable()):
                controls[name] = value
        result = dict(editable=source.engine, controls=controls, duration_frames=source.duration_frames,
                      fps=source.fps_num / source.fps_den)
        if len(controls) < len(params):
            result["more_controls"] = True
        return result
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        return {}


def checkout_overlay(ws: Workspace, path: str) -> dict:
    """Copy the verified source and parameters to a fresh project run without executing code."""
    match = _CUSTOM.fullmatch(path)
    if not match:
        raise ValueError("Expected a custom overlay catalog path")
    if match[1] == "title":
        return _checkout_graphics(ws, path)
    if match[1] == "graphic":
        raise ValueError("This MOV has no editable source. Use the catalog path directly.")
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


def _check_overlay(movie: Path) -> None:
    """Require a visible image and some transparency anywhere in the movie."""
    import av

    visible = transparent = False
    with av.open(str(movie), format="mov") as container:
        if not container.streams.video:
            raise ValueError("Expected a video stream")
        for frame in container.decode(video=0):
            alpha = frame.to_ndarray(format="rgba")[:, :, 3]
            visible |= bool(alpha.max())
            transparent |= alpha.min() < 255
    if not visible or not transparent:
        raise ValueError("Expected visible graphics with transparency")


def save_graphics_overlay(
    workspace: str | Path, slug: str, *, media: str, title: str, description: str,
    tags: list[str], blend_mode: BlendMode = "normal", personal: bool = False,
) -> str:
    """Publish a transparent MOV or a verified editable graphics package.

    Args:
        personal: Publish to the shared overlays even when the user chose a project folder.

    Returns:
        Catalog path. Repeated publication retains the original labels.
    """
    ws = Workspace(Path(workspace))
    _validate_slug(slug)
    labels = _Labels(title=title, description=description, tags=tags, blend_mode=blend_mode)
    movie = direct(ws.root / media)
    if not movie.is_relative_to(ws.root) or movie.suffix.lower() != ".mov" or not movie.is_file():
        raise ValueError("Expected a workspace MOV file")
    packaged = movie.name == graphics_bundle.MOVIE and (movie.parent / graphics_bundle.SIDECAR).exists()
    snapshot = graphics_bundle.inventory(movie.parent) if packaged else None
    name = graphics_bundle.MOVIE if packaged else "graphic.mov"
    identity = digest_json(snapshot) if packaged else file_digest(movie)
    folder, prefix = _folder(ws, slug, personal)
    target = direct(folder / identity[:24])
    if not target.exists():
        with StagingDirectory(dir=folder, prefix=".overlay-stage-") as tmp:
            stage = Path(tmp) / "revision"
            if snapshot is not None:
                graphics_bundle.copy_bundle(movie.parent, stage, snapshot)
            else:
                stage.mkdir()
                shutil.copyfile(movie, stage / name)
                if file_digest(stage / name) != identity:
                    raise ValueError("Overlay changed during publication")
                _check_overlay(stage / name)
            (stage / (name + ".json")).write_text(labels.model_dump_json(indent=2), encoding="utf8")
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if snapshot is None:
        _package(target, name)
    elif graphics_bundle.inventory(target) != snapshot:
        raise ValueError("Conflicting graphics revision")
    else:
        _Labels.model_validate_json(_read(target / "title.mov.json"))
    return f"{prefix}/custom/{slug}/{target.name}/{name}"


def _checkout_graphics(ws, path):
    movie = ws.visual_asset(path)
    if ":" not in path and movie != ws.root / path:
        raise ValueError("Redirected graphics package")
    root = movie.parent
    snapshot = graphics_bundle.inventory(root)
    if digest_json(snapshot)[:24] != root.name:
        raise ValueError("Invalid graphics package identity")
    labels = _Labels.model_validate_json(_read(root / "title.mov.json"))
    folder = ws.create_run("graphics-" + uuid4().hex)
    target = folder / "revision"
    with StagingDirectory(dir=folder) as tmp:
        stage = Path(tmp) / "revision"
        graphics_bundle.copy_bundle(root, stage, snapshot)
        stage.rename(target)
    media = (target / graphics_bundle.MOVIE).relative_to(ws.root).as_posix()
    revision = load_graphics_revision(ws, media)
    return dict(
        path=path, revision=root.name, engine=snapshot["engine"], blend_mode=labels.blend_mode,
        media=media, entrypoint=revision.entrypoint, controls=revision.source.parameters,
        metadata=revision.metadata,
        next="Review local code and dependencies before rendering. Run the edited scene locally.",
    )
