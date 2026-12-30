"""Prepare editable graphics revisions and publish validated HyperFrames renders."""

import json
import logging
import os
import posixpath
import re
import shutil
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Optional, Sequence
from uuid import uuid4

from clipflow.core.contracts.graphics import GraphicsSource
from clipflow.core.files import StagingDirectory, digest_json, file_digest, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.bundle import MOVIE, publish_render
from clipflow.picture.graphics.hyperframes import (
    GraphicsProfile,
    render_hyperframes,
    validate_graphics_render,
)
from clipflow.picture.graphics.sources import load_graphics_revision

MAX_SCENE_FILES = 2000
MIN_FREE_BYTES = 2 * 10**9


def load_grants(raw: str) -> tuple:
    """Ignore invalid configuration and fall back to interactive approval."""
    try:
        entries = json.loads(raw)
        if isinstance(entries, list) and all(
            isinstance(entry, dict) and set(entry) == {"digest", "controls"}
            and isinstance(entry["digest"], str) and isinstance(entry["controls"], dict)
            for entry in entries
        ):
            return tuple(entries)
    except (ValueError, RecursionError):
        pass
    return ()


def scene_grant(entrypoint: str, files: list, parameters: dict, controls: dict) -> dict:
    """Pin the entrypoint, declared files, control types and all fixed values."""
    for key, kind in controls.items():
        value = parameters.get(key)
        if isinstance(value, str):
            if kind == "color" and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                continue
            if kind == "text" and 0 < len(value) <= 128 and all(
                c.isalnum() or c in " -_!?,." for c in value
            ):
                continue
        raise ValueError(f"Invalid or missing scene control: {key}")
    fixed = {k: v for k, v in parameters.items() if k not in controls}
    digest = digest_json(["clipflow.scene/1", entrypoint, files, fixed, controls])
    return {"digest": digest, "controls": controls}


def matches_grant(grants: tuple, entrypoint: str, files: list, parameters: dict) -> bool:
    """Evaluate the same file hashes used to verify the staged render."""
    for grant in grants:
        try:
            if grant == scene_grant(entrypoint, files, parameters, grant["controls"]):
                return True
        except ValueError:
            continue
    return False


@contextmanager
def _render_directory(run: Path):
    """Allow a Windows browser process to release its temporary working directory."""
    temporary = StagingDirectory(dir=run)
    try:
        yield temporary.name
    finally:
        for delay in (0.1, 0.3, 0.6, 0):
            try:
                temporary.cleanup()
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) != 32:
                    raise
                if delay:
                    time.sleep(delay)
                else:
                    logging.getLogger(__name__).warning("Temporary render files still in use: %s", temporary.name)


def prepare_graphics_rerender(
    ws: Workspace,
    *,
    parameters: dict,
    media: str,
) -> dict:
    """Prepare a new graphics revision without executing scripts.

    Args:
        parameters: Replacements for existing top-level parameter values.
    """
    revision = load_graphics_revision(ws, media)
    source = revision.source
    blender = source.engine == "blender"
    if blender and source.entrypoint != "scene/scene.py":
        raise ValueError("Expected a Blender scene/scene.py entrypoint")
    if not blender and source.engine != "hyperframes":
        raise ValueError("Unsupported graphics engine")
    if not blender and source.entrypoint != "scene/index.html":
        raise ValueError("Expected a HyperFrames scene/index.html entrypoint")

    unknown = parameters.keys() - source.parameters.keys()
    if unknown:
        raise ValueError(f"Unknown graphics parameters: {sorted(unknown)}")
    merged = {**source.parameters, **parameters}
    if merged == source.parameters:
        raise ValueError("No graphics parameters changed")

    scene = Path(revision.entrypoint).parent
    assets = []
    for asset in source.assets:
        if asset == "params.json" or (blender and asset == "render/scene.blend"):
            continue
        path = PureWindowsPath(asset)
        if not path.parts or path.parts[0] != "scene":
            raise ValueError(f"Unsupported graphics asset location: {asset}")
        assets.append(path.relative_to("scene").as_posix())

    return {
        **({"engine": "blender"} if blender else {}),
        "require_transparency": source.alpha_mode != "opaque",
        "scene": scene.as_posix(),
        "assets": tuple(assets),
        "parameters": merged,
        "source_id": source.id,
        "revision": source.revision + 1,
        "width": source.width,
        "height": source.height,
        "fps": Fraction(source.fps_num, source.fps_den),
        "duration_frames": source.duration_frames,
    }


def _scene_files(ws: Workspace, scene: Path, assets: tuple[str, ...], entrypoint: str):
    """Resolve the entrypoint and declared scene files."""
    for name in (entrypoint, *assets):
        relative = PureWindowsPath(name)
        if not relative.parts or relative.anchor or ".." in relative.parts or ":" in name:
            raise ValueError(f"Expected a scene-relative path: {name}")
        source = ws.contained(scene.joinpath(*relative.parts))
        if not source.is_relative_to(scene) or not source.is_file():
            raise ValueError(f"Missing or external scene file: {name}")
        yield relative, source


def scene_folder(ws: Workspace, scene: str) -> Path:
    """Return a scene directory inside the workspace, never the workspace itself."""
    origin = ws.contained(ws.root / scene)
    if not origin.is_dir() or origin == ws.root:
        raise ValueError("Expected a dedicated scene directory")
    return origin


def scene_assets(ws: Workspace, scene: str, assets: Optional[Sequence[str]], entrypoint: str) -> tuple[str, ...]:
    """Return the declared scene files, or every file of the scene folder when none were declared.

    A declared folder stands for its files. Hidden files, caches, installed packages and Blender backups are left out.

    Raises:
        ValueError: The folder holds too many files to be a scene, so the needed ones must be listed.
    """
    origin, found = scene_folder(ws, scene), []
    for name in assets or ():
        folder = (origin / name).resolve()
        if folder.is_dir() and folder.is_relative_to(origin):
            found.extend(_folder_files(origin, folder, entrypoint))
        else:
            found.append(name)
    if not assets:
        found = _folder_files(origin, origin, entrypoint)
        if len(found) > MAX_SCENE_FILES:
            raise ValueError(f"The scene folder holds {len(found)} files. List the ones it needs in assets "
                             "or move renders out of it.")
    return tuple(dict.fromkeys(found))


def check_render_inputs(ws: Workspace, scene: str, entrypoint: str, assets: Sequence[str]) -> None:
    """Stop before a long render that is bound to fail.

    Raises:
        FileNotFoundError: The page loads a local script that is not among the scene files.
        OSError: The workspace disk is almost full.
    """
    free = shutil.disk_usage(ws.root).free
    if free < MIN_FREE_BYTES:
        raise OSError(f"Only {free / 1e9:.1f} GB is free. A render needs at least {MIN_FREE_BYTES / 1e9:.0f} GB.")
    page = scene_folder(ws, scene) / entrypoint
    if page.suffix == ".html" and page.is_file():
        text = re.sub(r"<!--.*?-->", "", page.read_text(encoding="utf-8", errors="replace"), flags=re.S)
        for name in re.findall(r"""<script\b[^>]*\bsrc\s*=\s*["']([^"':?#]+)["']""", text):
            if not name.startswith("/") and posixpath.normpath(name) not in assets:
                raise FileNotFoundError(f"index.html loads {name}, which is not among the scene files. Copy it there. "
                                        "clipflow doctor lists the installed gsap path.")


def _folder_files(origin: Path, top: Path, entrypoint: str) -> list[str]:
    """List the usable files below `top`, relative to the scene folder `origin`."""
    found = []
    for folder, folders, files in os.walk(top):
        folders[:] = sorted(name for name in folders if not name.startswith(".")
                            and name not in ("__pycache__", "node_modules"))
        for name in sorted(files):
            path = Path(folder, name)
            relative = path.relative_to(origin).as_posix()
            if relative != entrypoint and not name.startswith(".") and not re.fullmatch(r"\.blend\d+", path.suffix):
                found.append(relative)
    return found


def scene_hashes(ws: Workspace, scene: str, assets: tuple[str, ...], entrypoint: str) -> list:
    """Hash the entrypoint and declared dependencies in staging order."""
    origin = scene_folder(ws, scene)
    return [(path.as_posix(), file_digest(file)) for path, file in _scene_files(ws, origin, assets, entrypoint)]


def graphics_approval(
    ws: Workspace, scene: str, assets: tuple[str, ...], parameters: dict, entrypoint: str, grants: tuple,
) -> tuple[str, bool]:
    """Bind the trust decision and staging check to one snapshot."""

    files = scene_hashes(ws, scene, assets, entrypoint)
    return digest_json([files, parameters]), matches_grant(grants, entrypoint, files, parameters)


def graphics_fingerprint(ws: Workspace, scene: str, assets: tuple[str, ...], parameters: dict) -> str:
    """Bind approval to local scene files and parameters."""
    return graphics_approval(ws, scene, assets, parameters, "index.html", ())[0]


def copy_graphics_scene(
    ws: Workspace, scene: Path, assets: tuple[str, ...], target: Path, entrypoint: str = "index.html",
) -> tuple[str, ...]:
    """Copy only the entrypoint and declared files while preserving relative paths."""
    names = []
    for relative, source in _scene_files(ws, scene, assets, entrypoint):
        destination = target.joinpath(*relative.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        names.append("scene/" + relative.as_posix())
    return tuple(names[1:])


def render_graphics_revision(
    ws: Workspace,
    *,
    node: Path,
    cli: Path,
    scene: str,
    assets: tuple[str, ...],
    parameters: dict,
    source_id: str,
    revision: int,
    width: int,
    height: int,
    fps: Fraction,
    duration_frames: int,
    profile: GraphicsProfile = "lossless",
    require_transparency: bool = True,
    trusted: bool = False,
    approved_fingerprint: Optional[str] = None,
) -> dict:
    """Render declared local files and publish one verified revision.

    Args:
        assets: Paths relative to the scene directory, excluding index.html.
        revision: Caller-supplied positive version number for this graphics source.
        require_transparency: Reject an overlay without transparent pixels. Use `False` for a full-frame picture.

    Returns:
        Workspace-relative media and metadata paths with the validation report.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted HyperFrames scenes")
    if type(revision) is not int or revision < 1 or not source_id.strip():
        raise ValueError("Expected a source ID and a positive revision")
    origin = scene_folder(ws, scene)
    cli = cli.resolve(strict=True)
    package = json.loads((cli.parent.parent / "package.json").read_bytes())
    if package.get("name") not in ("hyperframes", "@hyperframes/cli") or not package.get("version"):
        raise ValueError("Expected an installed HyperFrames CLI package")

    run = ws.create_run("graphics-" + uuid4().hex)
    final = run / f"v{revision:03d}"
    with _render_directory(run) as temp:
        work = Path(temp)
        bundle = work / "revision"
        names = copy_graphics_scene(ws, origin, assets, bundle / "scene")
        params = bundle / "params.json"
        write_json_atomic(params, parameters, overwrite=False)
        # HyperFrames can write local caches beside index.html during a render.
        scene_copy = shutil.copytree(bundle / "scene", work / "scene")
        if approved_fingerprint is not None:
            staged = graphics_fingerprint(
                ws, scene_copy.relative_to(ws.root).as_posix(), assets, json.loads(params.read_bytes())
            )
            if staged != approved_fingerprint:
                raise ValueError(
                    "Graphics inputs changed after approval was requested. Request approval again."
                )
        movie = render_hyperframes(
            node=node,
            cli=cli,
            scene=scene_copy,
            parameters=params,
            output_root=work,
            fps=fps,
            profile=profile,
            trusted=trusted,
        )
        report = validate_graphics_render(
            movie,
            width=width,
            height=height,
            fps=fps,
            duration_frames=duration_frames,
            profile=profile,
            require_transparency=require_transparency,
        )
        output = movie.rename(bundle / MOVIE)
        source = GraphicsSource(
            id=source_id,
            revision=revision,
            engine="hyperframes",
            engine_version=package["version"],
            entrypoint="scene/index.html",
            assets=(*names, "params.json"),
            parameters=json.loads(params.read_bytes()),
            width=width,
            height=height,
            fps_num=fps.numerator,
            fps_den=fps.denominator,
            duration_frames=duration_frames,
            alpha_mode="straight" if require_transparency else "opaque",
            output_sha256=file_digest(output),
        )
        paths = publish_render(ws, bundle, final, source)
    return {**paths, "validation": report}
