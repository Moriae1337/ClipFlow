"""Edit and render layered compositions stored as revisions."""

from __future__ import annotations

import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

import numpy as np

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.compositing import BlendMode, Despill, LayerMask, LayerMatte
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.layer_effects import Opacity
from clipflow.core.contracts.layer import LayerGrade, VisualLayer
from clipflow.core.contracts.mask import MaskRegistry
from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.core.files import digest_json, write_json_atomic
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.python.runtime import prepare_python
from clipflow.picture.overlays.assets import materialize
from clipflow.picture.rendering.overlay_sources import (
    base_composition,
    fit_mask,
    overlay_metadata,
    preview_layers,
    sample_source_alpha,
    source_cycle,
    source_mask_index,
)
from clipflow.picture.segmentation.mask_registry import MaskRegistryStore


def replace_layer_source(
    scene: Composition,
    layer_id: str,
    source_id: str,
) -> Composition:
    """Replace one file-backed source without mutating the scene.

    Raises:
        ValueError: If the target is missing, reserved or virtual.
    """
    if layer_id == "base":
        raise ValueError("Cannot replace the base layer")

    def replace(
        layers: tuple[VisualLayer, ...],
    ) -> tuple[VisualLayer, ...] | None:
        for index, layer in enumerate(layers):
            if layer.id == layer_id:
                if layer.children or layer.adjustment:
                    raise ValueError("Virtual layers have no file source")

                updated = VisualLayer.model_validate({**layer.model_dump(), "source_id": source_id})
            elif layer.children:
                children = replace(layer.children)
                if children is None:
                    continue
                updated = layer.model_copy(update={"children": children})
            else:
                continue

            return (*layers[:index], updated, *layers[index + 1 :])

        return None

    layers = replace(scene.layers)
    if layers is None:
        raise ValueError(f"Unknown layer ID: {layer_id}")

    return scene.model_copy(update={"layers": layers})


_MAX_BYTES = 8 * 1024 * 1024


def _check_stack(layer: VisualLayer) -> None:
    if any(op.kind == "displacement_map" and op.asset_path is not None for op in layer.effects.effects):
        raise ValueError(f"Layer {layer.id}: external displacement maps are not supported in file previews")


def _check_source(path: Path, layer: VisualLayer, plan: Composition) -> None:
    _check_stack(layer)
    meta = overlay_metadata(path)
    source_cycle(layer, plan, meta, still=path.suffix.lower() == ".png")


def load_composition_plan(ws: Workspace, name: str) -> Composition:
    """Load a composition document without resolving its media."""
    return Composition.model_validate_json(ws.document(name, ".composition.json", 8).read_bytes())


def _load(ws: Workspace, name: str) -> Composition:
    plan = load_composition_plan(ws, name)
    if not plan.layers or plan.layers[0].id != "base":
        raise ValueError("Expected a base video at the bottom of the composition")
    base = plan.layers[0]
    ws.video(base.source_id, allow_generated=True)
    if base != VisualLayer(id="base", source_id=base.source_id, duration_frames=plan.duration_frames):
        raise ValueError("Base layer must cover the full timeline without edits")
    for layer in plan.walk():
        if layer.id != "base" and not (layer.children or layer.adjustment):
            materialize(ws, layer.source_id)
    return plan


def _mask_reader(ws: Workspace, plan: Composition) -> Callable[[LayerMask, int], np.ndarray | None] | None:
    """Resolve one registry snapshot and cache coverage only near the current output frame."""
    refs = [
        (layer, ref)
        for layer in plan.walk()
        for ref in (
            layer.mask,
            layer.include_mask,
            layer.exclude_mask,
            layer.despill.protection_mask if layer.despill else None,
        )
        if ref is not None
    ]
    if not refs:
        return None
    store = MaskRegistryStore(ws.root)
    ws.contained(store.path)
    registry = MaskRegistry(masks=store.list_masks())
    tracks = {}
    clocks = {}
    for layer, ref in refs:
        name, version = ref.mask_id, ref.version
        track = registry.get(name).resolve(version)
        grid = plan
        if ref.time_space == "source":
            if layer.source_id.lower().endswith(".png"):
                raise ValueError("Source-time masks require a video.")
            if layer.id not in clocks:
                path = materialize(ws, layer.source_id)
                grid = base_composition(path, layer.source_id, layer.id)
                meta = overlay_metadata(path)
                cycle = source_cycle(layer, plan, meta, still=False)
                clocks[layer.id] = grid, cycle, Fraction(meta["time_base"])
            grid = clocks[layer.id][0]
        track.validate_compatibility(
            source_id=grid.layers[0].source_id,
            width=grid.width,
            height=grid.height,
            fps=grid.fps,
            total_frames=grid.duration_frames,
        )
        if not ws.contained(ws.root / track.asset_path).is_file():
            raise ValueError(f"Missing archive for mask {name}")
        tracks[name, version] = track

    cache: dict[tuple, np.ndarray] = {}
    guard = Lock()

    def sample(ref, frame, index):
        track = tracks[ref.mask_id, ref.version]
        if not track.start_frame <= index < track.start_frame + track.frame_count:
            return None
        key = (frame, track, index)
        # Up to three neighboring output frames are composited at once.
        with guard:
            for old in [item for item in cache if abs(item[0] - frame) > 3]:
                del cache[old]
            if key not in cache:
                cache[key] = fit_mask(store.storage.read_frame(track, index), plan)
            return cache[key]

    def read_mask(ref: LayerMask, frame: int) -> np.ndarray | None:
        return sample(ref, frame, frame)

    def at_source(ref, frame, layer):
        grid, cycle, tick = clocks[layer.id]
        index = source_mask_index(layer, frame - layer.start_frame, cycle, plan.fps, grid.fps, tick)
        return sample(ref, frame, index)

    read_mask.at_source = at_source  # type: ignore[attr-defined]  # `mask_at` looks for it.
    return read_mask


def _describe(ws: Workspace, name: str, plan: Composition) -> dict:
    return {
        "composition": ws.contained(ws.root / name).relative_to(ws.root).as_posix(),
        "revision": digest_json(plan.model_dump(mode="json")),
        "order": [layer.id for layer in plan.layers],
        "duration_frames": plan.duration_frames,
        "width": plan.width,
        "height": plan.height,
        "fps": str(plan.fps),
    }


def _save(
    ws: Workspace,
    plan: Composition,
    layers: list[VisualLayer],
    *,
    replacement: tuple[Composition, str, bool] | None = None,
) -> dict:
    updated = Composition.model_validate({**plan.model_dump(), "layers": layers})
    prepare_python(ws, updated.layers, updated.fps)
    _mask_reader(ws, updated)
    if replacement is not None:
        previous, layer_id, allow_alpha_loss = replacement
        check_alpha_replacement(ws, previous, updated, layer_id, allow_alpha_loss)
    payload = updated.model_dump(mode="json")
    if len(json.dumps(payload, indent=2)) > _MAX_BYTES:
        raise ValueError("Composition JSON exceeds 8 MiB")
    path = ws.create_run("composition_" + uuid4().hex) / "edit.composition.json"
    write_json_atomic(path, payload, overwrite=False)
    return _describe(ws, str(path), updated)


def _base_plan(ws: Workspace, video: str | None, composition: str | None) -> Composition:
    if composition is not None and video is None:
        return _load(ws, composition)
    if video is None or composition is not None:
        raise ValueError("Supply exactly one of video or composition")
    base = ws.video(video, allow_generated=True)
    return base_composition(base, base.relative_to(ws.root).as_posix(), uuid4().hex)


def add_overlay(
    ws: Workspace,
    *,
    path: str,
    layer_id: str,
    start_frame: int,
    duration_frames: int,
    video: str | None = None,
    composition: str | None = None,
    source_start_seconds: float = 0.0,
    source_end_seconds: float | None = None,
    speed: float = 1.0,
    loop: bool = False,
    reverse: bool = False,
    blend_mode: BlendMode = "normal",
    opacity: float | ScalarCurve = 1.0,
    effects: EffectStack | None = None,
    mask: LayerMask | None = None,
    include_mask: LayerMask | None = None,
    exclude_mask: LayerMask | None = None,
    mask_space: Literal["canvas", "layer"] = "canvas",
    despill: Despill | None = None,
    blend_strength: float | ScalarCurve = 1.0,
    track_matte: LayerMatte | None = None,
    matte_only: bool = False,
) -> dict:
    """Create a composition on first use or append to an existing revision."""
    plan = _base_plan(ws, video, composition)
    source = materialize(ws, path)
    layer = VisualLayer(
        id=layer_id,
        source_id=source.relative_to(ws.root).as_posix(),
        start_frame=start_frame,
        duration_frames=duration_frames,
        source_start_seconds=source_start_seconds,
        source_end_seconds=source_end_seconds,
        speed=speed,
        loop=loop,
        reverse=reverse,
        blend_mode=blend_mode,
        opacity=Opacity(value=opacity),
        effects=EffectStack() if effects is None else effects,
        include_mask=include_mask,
        exclude_mask=exclude_mask,
        mask_space=mask_space,
        despill=despill,
        blend_strength=blend_strength,
        mask=mask,
        track_matte=track_matte,
        matte_only=matte_only,
    )
    _check_source(source, layer, plan)
    return _save(ws, plan, [*plan.layers, layer])


def prepare_source_replacement(
    ws: Workspace,
    scene: Composition,
    layer_id: str,
    source: str,
) -> Composition:
    """Validate a local replacement and preserve layer controls."""
    path = materialize(ws, source)
    source_id = path.relative_to(ws.root).as_posix()

    updated = replace_layer_source(scene, layer_id, source_id)

    previous = next(layer for layer in scene.walk() if layer.id == layer_id)
    if path.samefile(materialize(ws, previous.source_id)):
        raise ValueError("Use a different file for a new source revision")

    layer = next(layer for layer in updated.walk() if layer.id == layer_id)
    _check_source(path, layer, updated)

    return updated


def check_alpha_replacement(
    ws: Workspace,
    previous: Composition,
    updated: Composition,
    layer_id: str,
    allow_alpha_loss: bool = False,
) -> None:
    """Reject sampled transparency loss unless explicitly allowed."""
    old = next(layer for layer in previous.walk() if layer.id == layer_id)
    new = next(layer for layer in updated.walk() if layer.id == layer_id)
    old_alpha = sample_source_alpha(materialize(ws, old.source_id), old, previous)
    if min(old_alpha) == 255:
        return

    new_alpha = sample_source_alpha(materialize(ws, new.source_id), new, updated)
    if min(new_alpha) == 255 and not allow_alpha_loss:
        raise ValueError(
            f"Layer {layer_id}: replacement may lose transparency. "
            "The previous source contains sampled transparency, "
            "but all sampled replacement frames are opaque. "
            "Set allow_alpha_loss=True to accept this change."
        )


def replace_composition_source(
    ws: Workspace,
    composition: str,
    layer_id: str,
    source: str,
    allow_alpha_loss: bool = False,
) -> dict:
    """Save a source replacement with pinned mask versions."""
    scene = _load(ws, composition)
    updated = prepare_source_replacement(ws, scene, layer_id, source)
    pinned = _pin_masks(ws, updated)

    return _save(ws, pinned, list(pinned.layers), replacement=(scene, layer_id, allow_alpha_loss))


def update_layer(ws: Workspace, composition: str, layer_id: str, changes: dict, index: int | None) -> dict:
    """Revise one placement, optionally moving it to a one-based overlay position."""
    plan = _load(ws, composition)

    def locate(items):
        for i, item in enumerate(items):
            if item.id == layer_id:
                return items, i
            if item.children:
                found = locate(item.children)
                if found:
                    return found
        return None

    found = locate(plan.layers)
    if not found or layer_id == "base":
        raise ValueError("Select an existing overlay ID, excluding base")
    siblings, old = found
    nested = siblings is not plan.layers
    layers = list(siblings)
    if index is not None and not 1 <= index <= len(layers) - int(not nested):
        raise ValueError("Overlay index must be between 1 and the overlay count")
    patch = {key: value for key, value in changes.items() if value is not None}
    for key in ("mask", "track_matte", "include_mask", "exclude_mask", "despill", "grade"):
        if patch.pop(f"clear_{key}", False):
            if key in patch:
                raise ValueError(f"Cannot set and clear {key} together")
            patch[key] = None
    if patch.keys() - {
        "start_frame",
        "duration_frames",
        "source_start_seconds",
        "enabled",
        "source_end_seconds",
        "speed",
        "loop",
        "reverse",
        "include_mask",
        "exclude_mask",
        "despill",
        "mask_space",
        "blend_strength",
        "opacity",
        "blend_mode",
        "effects",
        "grade",
        "mask",
        "track_matte",
        "matte_only",
    }:
        raise ValueError("Unknown or immutable layer property")
    if not patch and index is None:
        raise ValueError("Supply a layer change or index")
    if "opacity" in patch:
        patch["opacity"] = Opacity(value=patch["opacity"])
    layer = VisualLayer.model_validate({**layers.pop(old).model_dump(), **patch})
    if not (layer.children or layer.adjustment):
        _check_source(materialize(ws, layer.source_id), layer, plan)
    else:
        _check_stack(layer)
    layers.insert(old if index is None else index - int(nested), layer)

    def rebuild(items):
        if items is siblings:
            return tuple(layers)
        return tuple(
            item.model_copy(update={"children": rebuild(item.children)}) if item.children else item
            for item in items
        )

    return _save(ws, plan, list(rebuild(plan.layers)))


def inspect_composition(ws: Workspace, composition: str) -> dict:
    """Return the ordered editable layer records, including disabled placements."""
    plan = _load(ws, composition)
    return {**_describe(ws, composition, plan), "layers": plan.model_dump(mode="json")["layers"]}


def preview_composition(
    ws: Workspace, composition: str, start_frame: int, duration_frames: int | None
) -> dict:
    """Preview a half-open frame interval without replacing its source revision."""
    plan = _load(ws, composition)
    count = plan.duration_frames - start_frame if duration_frames is None else duration_frames
    if start_frame < 0 or count < 1 or start_frame + count > plan.duration_frames:
        raise ValueError("Preview range outside composition")
    paths = resolve_files(ws, plan)
    read_mask = _mask_reader(ws, plan)
    output = ws.create_run("preview_" + uuid4().hex) / "preview.mp4"
    result = preview_layers(plan, paths, start_frame, count, output, read_mask=read_mask)
    result.pop("video")
    return {
        **result,
        "composition": composition,
        "start_frame": start_frame,
        "preview": output.relative_to(ws.root).as_posix(),
    }


def resolve_files(ws: Workspace, plan: Composition) -> dict[str, Path]:
    """Validate the base clock and resolve all physical inputs before rendering."""
    prepare_python(ws, plan.layers, plan.fps)
    paths = {"base": ws.video(plan.layers[0].source_id, allow_generated=True)}
    actual = base_composition(paths["base"], plan.layers[0].source_id, plan.id)
    if actual != plan.model_copy(update={"layers": plan.layers[:1]}):
        raise ValueError("Base video geometry or timing changed")
    for layer in plan.walk():
        if layer.id == "base":
            continue
        _check_stack(layer)
        if layer.children or layer.adjustment:
            continue
        paths[layer.id] = materialize(ws, layer.source_id)
    return paths


def snapshot(ws: Workspace, composition: str) -> Composition:
    """Pin every live mask reference against one registry snapshot."""
    result = _pin_masks(ws, _load(ws, composition))
    _mask_reader(ws, result)
    return result


def _pin_masks(ws: Workspace, plan: Composition) -> Composition:
    store = MaskRegistryStore(ws.root)
    ws.contained(store.path)
    registry = MaskRegistry(masks=store.list_masks())

    def pin(layer):
        for ref in (
            layer.get("mask"),
            layer.get("include_mask"),
            layer.get("exclude_mask"),
            (layer.get("despill") or {}).get("protection_mask"),
        ):
            if ref and ref.get("version") is None:
                ref["version"] = registry.get(ref["mask_id"]).active_version
        for child in layer.get("children", []):
            pin(child)

    data = plan.model_dump(mode="json")
    for layer in data["layers"]:
        pin(layer)
    return Composition.model_validate(data)


def prepare_project_layers(ws: Workspace, scene: Composition):
    """Validate file-backed layers above the project frame supplied in memory."""
    paths = {}
    for layer in scene.walk():
        if layer.id == "base":
            continue
        if layer.children or layer.adjustment:
            _check_stack(layer)
            continue
        path = materialize(ws, layer.source_id)
        _check_source(path, layer, scene)
        paths[layer.id] = path
    pinned = _pin_masks(ws, scene)
    prepare_python(ws, pinned.layers, pinned.fps)
    return pinned, paths, _mask_reader(ws, pinned)


def _scheduled_vfx(layers, start, end):
    """List enabled stacks in half-open output ranges, without inferring pixel visibility."""
    for layer in layers:
        left = max(start, layer.start_frame)
        right = min(end, layer.start_frame + layer.duration_frames)
        if not layer.enabled or left >= right:
            continue
        if layer.effects.effects:
            yield {
                "layer_id": layer.id,
                "start_frame": left,
                "end_frame_exclusive": right,
                "effects": [effect.kind for effect in layer.effects.effects],
            }
        yield from _scheduled_vfx(layer.children, left, right)


def render_final(ws: Workspace, composition: str, profile: str, include_audio: bool) -> dict:
    """Render a complete composition and retain the original and pinned recipes."""
    formats = {"mp4": ("preview", ".mp4"), "prores": ("prores", ".mov"), "ffv1": ("ffv1", ".mkv")}
    codec, suffix = formats[profile]
    plan = snapshot(ws, composition)
    paths = resolve_files(ws, plan)
    reader = _mask_reader(ws, plan)
    folder = ws.create_run("final_" + uuid4().hex)
    recipe = folder / "pinned.composition.json"
    payload = plan.model_dump(mode="json")
    write_json_atomic(recipe, payload, overwrite=False)
    output = folder / ("composition" + suffix)
    result = preview_layers(
        plan,
        paths,
        0,
        plan.duration_frames,
        output,
        read_mask=reader,
        profile=codec,
        include_audio=include_audio,
    )
    return {
        **result,
        "composition": recipe.relative_to(ws.root).as_posix(),
        "original": composition,
        "revision": digest_json(payload),
        "vfx_layers": list(_scheduled_vfx(plan.layers, 0, plan.duration_frames)),
        "video": output.relative_to(ws.root).as_posix(),
    }


def precompose(ws: Workspace, composition: str, layer_ids: list[str], group_id: str) -> dict:
    """Isolate consecutive overlays on a transparent canvas without changing their clocks."""
    plan = _load(ws, composition)
    ids = [layer.id for layer in plan.layers]
    if not layer_ids or layer_ids[0] not in ids[1:]:
        raise ValueError("Select consecutive overlays above the base.")
    start = ids.index(layer_ids[0])
    end = start + len(layer_ids)
    if ids[start:end] != layer_ids:
        raise ValueError("Select consecutive overlays in bottom-to-top order.")
    group = VisualLayer(
        id=group_id, source_id="@group", duration_frames=plan.duration_frames, children=plan.layers[start:end]
    )
    return _save(ws, plan, [*plan.layers[:start], group, *plan.layers[end:]])


def add_adjustment(
    ws: Workspace,
    composition: str | None,
    layer_id: str,
    effects: EffectStack | None,
    start_frame: int,
    duration_frames: int,
    mask: LayerMask | None,
    *,
    video: str | None = None,
    grade: LayerGrade | None = None,
) -> dict:
    """Apply an editable stack to the picture already composed below it."""
    if effects is None and grade is None:
        raise ValueError("Supply an effect stack or a color grade.")
    plan = _base_plan(ws, video, composition)
    layer = VisualLayer(
        id=layer_id,
        source_id="@adjustment",
        adjustment=True,
        effects=effects if effects is not None else EffectStack(),
        grade=grade,
        start_frame=start_frame,
        duration_frames=duration_frames,
        mask=mask,
    )
    _check_stack(layer)
    return _save(ws, plan, [*plan.layers, layer])
