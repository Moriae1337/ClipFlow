"""Prepare editable graphics revisions and publish validated HyperFrames renders."""

import json
import logging
import shutil
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Optional
from uuid import uuid4

from clipflow.application.mcp.graphics_bundle import record_render
from clipflow.application.mcp.graphics_sources import _sha256, inspect_graphics_source, save_graphics_source
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.graphics_source import GraphicsSource
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.rendering.hyperframes import GraphicsProfile, render_hyperframes, validate_graphics_render


@contextmanager
def _render_directory(run: Path):
    """Allow a Windows browser process to release its temporary working directory."""
    temporary = TemporaryDirectory(dir=run)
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
    media: Optional[str] = None,
    composition: Optional[str] = None,
    plan: Optional[str] = None,
    layer_id: Optional[str] = None,
    preview: bool = False,
) -> dict:
    """Prepare a new graphics revision without executing scripts.

    :param parameters: Replacements for existing top-level parameter values.
    """
    info = inspect_graphics_source(ws, media=media, composition=composition, plan=plan, layer_id=layer_id)
    source = GraphicsSource.model_validate(info["source"])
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
    if preview and not blender:
        raise ValueError("Saved previews require a Blender revision")
    if not preview and merged == source.parameters:
        raise ValueError("No graphics parameters changed")

    scene = Path(info["entrypoint"]).parent
    assets = []
    for asset in source.assets:
        if asset == "params.json" or (blender and asset == "render/scene.blend"):
            continue
        path = PureWindowsPath(asset)
        if not path.parts or path.parts[0] != "scene":
            raise ValueError(f"Unsupported graphics asset location: {asset}")
        assets.append(path.relative_to("scene").as_posix())

    return {
        **({"engine": "blender", "require_transparency": source.alpha_mode != "opaque"} if blender else {}),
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


def _scene_files(ws: Workspace, scene: Path, assets: tuple[str, ...], entrypoint: str = "index.html"):
    """Resolve the entrypoint and declared scene files."""
    for name in (entrypoint, *assets):
        relative = PureWindowsPath(name)
        if not relative.parts or relative.anchor or ".." in relative.parts or ":" in name:
            raise ValueError(f"Expected a scene-relative path: {name}")
        source = ws.contained(scene.joinpath(*relative.parts))
        if not source.is_relative_to(scene) or not source.is_file():
            raise ValueError(f"Missing or external scene file: {name}")
        yield relative, source


def scene_hashes(ws: Workspace, scene: str, assets: tuple[str, ...], entrypoint: str) -> list:
    """Hash the entrypoint and declared dependencies in staging order."""
    origin = ws.contained(ws.root / scene)
    if not origin.is_dir() or origin == ws.root:
        raise ValueError("Expected a dedicated scene directory")
    return [(path.as_posix(), _sha256(file)) for path, file in _scene_files(ws, origin, assets, entrypoint)]


def graphics_approval(
    ws: Workspace, scene: str, assets: tuple[str, ...], parameters: dict, entrypoint: str, grants: tuple,
) -> tuple[str, bool]:
    """Bind the trust decision and staging check to one snapshot."""
    from clipflow.application.mcp.scene_trust import matches_grant

    files = scene_hashes(ws, scene, assets, entrypoint)
    return digest_json([files, parameters]), matches_grant(grants, entrypoint, files, parameters)


def graphics_fingerprint(
    ws: Workspace, scene: str, assets: tuple[str, ...], parameters: dict, entrypoint: str = "index.html",
) -> str:
    """Bind approval to local scene files and parameters."""
    return graphics_approval(ws, scene, assets, parameters, entrypoint, ())[0]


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
    trusted: bool = False,
    approved_fingerprint: Optional[str] = None,
) -> dict:
    """Render declared local files and publish one verified revision.

    :param assets: Paths relative to the scene directory, excluding index.html.
    :param revision: Caller-supplied positive version number for this graphics source.
    :returns: Workspace-relative media and metadata paths with the validation report.
    """
    if trusted is not True:
        raise PermissionError("Only render trusted HyperFrames scenes")
    if type(revision) is not int or revision < 1 or not source_id.strip():
        raise ValueError("Expected a source ID and a positive revision")
    origin = ws.contained(ws.root / scene)
    if not origin.is_dir() or origin == ws.root:
        raise ValueError("Expected a dedicated scene directory")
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
        )
        output = movie.rename(bundle / "title.mov")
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
            alpha_mode="straight",
            output_sha256=_sha256(output),
        )
        media = output.relative_to(ws.root).as_posix()
        save_graphics_source(ws, media, source)
        record_render(bundle)
        bundle.rename(final)

    return {
        "media": (final / "title.mov").relative_to(ws.root).as_posix(),
        "metadata": (final / "title.mov.graphics.json").relative_to(ws.root).as_posix(),
        "validation": report,
    }
