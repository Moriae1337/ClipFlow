"""Single-step media operations on workspace paths: overlays, layers, color, frames and sound accents.

Each call resolves its paths, writes only into a fresh run folder and keeps no state; `clipflow.agent.jobs`
runs the operations that do.
"""

from pathlib import Path
from typing import Optional
from uuid import uuid4

from clipflow.core.files import StagingDirectory, publish_new
from clipflow.core.workspace import Workspace


def search_overlays(workspace: Workspace, query: str, folders: Optional[list[str]], page: int, limit: int,
                    providers: Optional[list[str]] = None) -> dict:
    """Browse local overlay candidates without opening media."""
    from clipflow.picture.overlays.providers import registry

    libraries = registry(workspace, folders)
    selected = ["local"] if providers is None else providers
    if len(selected) != 1 or selected[0] not in libraries:
        raise ValueError("Select one registered overlay provider: local")
    return libraries[selected[0]].search(query, page, limit)


def inspect_provider_overlay(workspace: Workspace, asset_id: str, frames: int = 6) -> dict:
    """Preview a single online candidate."""
    from clipflow.picture.overlays.providers import online_asset

    provider, key = online_asset(workspace, asset_id)
    return provider.inspect(key, frames)


def import_provider_overlay(workspace: Workspace, asset_id: str, quality: str) -> dict:
    """Acquire the chosen size and return a workspace path."""
    from clipflow.picture.overlays.providers import online_asset

    provider, key = online_asset(workspace, asset_id)
    return provider.import_asset(key, quality)


def inspect_overlay(workspace: Workspace, path: Optional[str] = None, frames: int = 6, asset_id: Optional[str] = None) -> dict:
    """Sample a local overlay independently of its placement."""
    from clipflow.picture.overlays.local_overlays import inspect_overlay
    from clipflow.picture.overlays.providers import registry, resolve

    if path is not None and asset_id is None:
        return inspect_overlay(workspace, path, frames)
    if path is None and asset_id is not None:
        provider, key = resolve(registry(workspace), asset_id)
        return provider.inspect(key, frames)
    raise ValueError("Supply exactly one of path or asset_id")


def import_overlay(workspace: Workspace, asset_id: str) -> dict:
    """Return a workspace path and the provider's provenance record."""
    from clipflow.picture.overlays.providers import registry, resolve

    provider, key = resolve(registry(workspace), asset_id)
    return provider.import_asset(key)


def composite_layers(workspace: Workspace, video: str, layers: list) -> dict:
    """Validate full-length overlays and publish a new MP4 only after verification."""
    from subprocess import SubprocessError

    from clipflow.picture.rendering.alpha_overlays import check_layer, probe_layer_media, render_composite
    from clipflow.source.inventory import probe_color_metadata, probe_video

    if not layers:
        raise ValueError("Expected at least one layer")

    def sdr(path: Path) -> dict:
        tags = probe_color_metadata(path)
        if (tags["color_transfer"] in ("smpte2084", "arib-std-b67")
                or tags["color_primaries"] == "bt2020" or (tags["bit_depth"] or 0) > 8):
            raise ValueError(f"{path.name}: expected 8-bit SDR, got {tags}")
        return tags

    source = workspace.video(video, allow_generated=True)
    color = sdr(source)
    base = probe_layer_media(source)
    resolved = []
    for number, item in enumerate(layers, 1):
        try:
            path = workspace.video(item.path, allow_generated=True)
            evidence = probe_layer_media(path)
            report = check_layer(base, evidence)
            if not report["compatible"]:
                raise ValueError(", ".join(report["problems"]))
            sdr(path)
        except (ValueError, OSError, RuntimeError, SubprocessError) as error:
            raise ValueError(f"Layer {number} ({item.path}): {error}") from error
        resolved.append((item, path))

    directory = workspace.create_run("composite-" + uuid4().hex)
    output = directory / "composite.mp4"
    with StagingDirectory(dir=directory) as work:
        temp = Path(work) / output.name
        warnings = render_composite(base, resolved, color, temp)
        meta = probe_video(temp)
        publish_new(temp, output)
    return {
        "output": output.relative_to(workspace.root).as_posix(),
        "layers_applied": len(resolved), "warnings": warnings,
        "duration": meta["duration_seconds"], "width": meta["width"], "height": meta["height"],
        "fps": meta["fps"], "has_audio": meta["has_audio"],
    }


def preview_grade(
    workspace: Workspace, video: str, start: float, end: float, gradient: Optional[list[str]] = None, mix: float = 0.65,
    curves: Optional[dict[str, list[list[float]]]] = None,
    exposure: float = 0.0, contrast: float = 1.0, saturation: float = 1.0,
    selective: Optional[list] = None, luma_mask: Optional[dict] = None,
    color_mask: Optional[dict] = None, bloom: Optional[dict] = None,
    glow: Optional[dict] = None, grain: Optional[dict] = None,
    vignette: Optional[dict] = None,
) -> dict:
    """Render a color preview into a fresh workspace directory."""
    from clipflow.picture.rendering.grade import (
        NEUTRAL,
        Bloom,
        ColorMask,
        FilmGrain,
        Glow,
        LumaMask,
        PrimaryGrade,
        SelectiveColor,
        Vignette,
        render_grade_preview,
        validate_grade,
    )
    from clipflow.source.inventory import probe_color_metadata, probe_video

    primary = PrimaryGrade(exposure, contrast, saturation)
    rules = [SelectiveColor.model_validate(rule) for rule in selective or []]
    effect = Bloom.model_validate(bloom) if bloom is not None else None
    halo = Glow.model_validate(glow) if glow is not None else None
    texture = FilmGrain.model_validate(grain) if grain is not None else None
    falloff = Vignette.model_validate(vignette) if vignette is not None else None
    validate_grade(gradient, mix, curves, primary, rules, effect, halo, texture, falloff)
    mask = LumaMask.model_validate(luma_mask) if luma_mask is not None else None
    color = ColorMask.model_validate(color_mask) if color_mask is not None else None
    source = workspace.video(video, allow_generated=True)
    if not 0 <= start < end <= probe_video(source)["duration_seconds"]:
        raise ValueError("Preview range outside video duration")
    tags = probe_color_metadata(source)
    if tags["pixel_format"] not in ("yuv420p", "yuv420p10le") or tags["color_range"] not in ("tv", "pc"):
        raise ValueError("Expected yuv420p or yuv420p10le with known range")
    if any(tags[k] != "bt709" for k in ("color_space", "color_primaries", "color_transfer")):
        raise ValueError("Grade previews require tagged SDR BT.709")
    output = workspace.create_run("grade-" + uuid4().hex) / "preview.mp4"
    render_grade_preview(
        source, output, stream_index=tags["stream_index"], color_range=tags["color_range"],
        start=start, end=end, gradient=gradient, mix=mix, curves=curves, primary=primary,
        selective=rules, luma_mask=mask, color_mask=color, bloom=effect, glow=halo, grain=texture,
        vignette=falloff,
    )
    return {
        "preview": output.relative_to(workspace.root).as_posix(),
        "source_start": start, "source_end": end, "gradient": gradient, "mix": mix,
        **({"curves": curves} if curves else {}),
        **({"vignette": falloff.model_dump()} if falloff else {}),
        **({"grain": texture.model_dump()} if texture else {}),
        **({"glow": halo.model_dump()} if halo else {}),
        **({"bloom": effect.model_dump()} if effect else {}),
        **({"color_mask": color.model_dump()} if color else {}),
        **({"luma_mask": mask.model_dump()} if mask else {}),
        **({"selective": [rule.model_dump() for rule in rules]} if rules else {}),
        **({"exposure": exposure, "contrast": contrast, "saturation": saturation} if primary != NEUTRAL else {}),
        **probe_video(output),
    }


def analyze_color(workspace: Workspace, video: str, timestamps: list[float], colors: int = 5) -> dict:
    """Measure color on workspace footage or a rendered preview."""
    from clipflow.source.color import analyze_color

    path = workspace.video(video, allow_generated=True)
    return analyze_color(path, timestamps, colors)


def inspect_frames(workspace: Workspace, video: str, timestamps: list[float]) -> dict:
    """Inspect workspace footage or an existing render."""
    from clipflow.editing.review.video_inspection import inspect_frames

    path = workspace.video(video, allow_generated=True)
    return inspect_frames(path, timestamps)


def mix_sfx(workspace: Workspace, video: str, cues: list, dry_run: bool = False) -> dict:
    """Validate media paths and render into a fresh workspace run."""
    from clipflow.sound.mix.accents import mix_sfx
    from clipflow.source.inventory import probe_video

    source = workspace.video(video, allow_generated=True)
    sounds = [(cue, workspace.sound_effect(cue.path)) for cue in cues]
    meta = probe_video(source)
    if not meta["has_audio"]:
        raise ValueError("Expected a finished video with audio")
    output = None if dry_run else workspace.create_run("sfx-" + uuid4().hex) / "mix.mp4"
    result = mix_sfx(source, sounds, meta["duration_seconds"], output)
    if output is not None:
        result["output"] = output.relative_to(workspace.root).as_posix()
    return result
