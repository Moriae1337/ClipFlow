"""Persist and evaluate mixed programs in an explicitly bounded MCP workspace."""

import shutil
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from typing import Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from clipflow.animation.edit import Change
from clipflow.animation.model import Animation, Effect
from clipflow.application.editing.effect_preset import EffectPreset, append_preset
from clipflow.application.editing.effect_program import EffectProgram, render_program
from clipflow.application.editing.program_edit import revise_program
from clipflow.application.editing.style_presets import builtin_payload
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.effect_stack import DisplacementEffect, EffectStack
from clipflow.contracts.effect_window import WindowedStack
from clipflow.contracts.temporal import TemporalEffect

_LIMIT = 8 * 1024 * 1024
_TARGETS = ("after_effects", "fusion", "capcut")
_POLICY = "SDR BT.709, first audio stream if present, premultiplied RGB over black. Output has no alpha."


class ProgramSource(BaseModel):
    """Bind an editable mixed program to a workspace video and trim in seconds."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    video: str = Field(min_length=1)
    source_start: float = Field(default=0.0, strict=True, ge=0)
    program: EffectProgram

    def clock(self) -> Animation:
        """Use the existing video decoder clock without inventing any effects."""
        return Animation(
            video=self.video,
            source_start=self.source_start,
            frames=self.program.frames,
            rate=self.program.rate,
        )


def _bind(ws: Workspace, plan: ProgramSource, *, portable: bool) -> ProgramSource:
    """Resolve all media on each load and store only workspace-relative paths."""

    def path_for(name: str, *, mapping: bool = False) -> str:
        if mapping and name.lower().endswith(".png"):
            path = ws.overlay(name)
            if path.suffix.lower() != ".png":
                raise ValueError("Expected a PNG map.")
        else:
            path = ws.video(name, allow_generated=not mapping)
        return path.relative_to(ws.root).as_posix() if portable else str(path)

    video = path_for(plan.video)
    program = _map_paths(plan.program, lambda name: path_for(name, mapping=True))
    return plan.model_copy(update={"video": video, "program": program})


def _map_paths(program: EffectProgram, replace: Callable[[str], str]) -> EffectProgram:
    steps = []
    for step in program.steps:
        if isinstance(step, EffectStack):
            effects = tuple(
                op.model_copy(update={"asset_path": replace(op.asset_path)})
                if isinstance(op, DisplacementEffect) and op.asset_path is not None
                else op
                for op in step.effects
            )
            step = step.model_copy(update={"effects": effects})
        steps.append(step)
    return program.model_copy(update={"steps": tuple(steps)})


def _payload(plan: ProgramSource | EffectPreset) -> bytes:
    data = plan.model_dump_json(indent=2, exclude_none=True).encode()
    if len(data) > _LIMIT:
        raise ValueError("Effect program exceeds 8 MiB.")
    return data


def _load(ws: Workspace, path: str) -> tuple[ProgramSource, str]:
    src = ws.contained(ws.root / path)
    if not src.name.endswith(".effects.json") or not src.is_file() or src.stat().st_size > _LIMIT:
        raise ValueError("Expected an existing workspace .effects.json file up to 8 MiB.")
    data = src.read_bytes()
    plan = ProgramSource.model_validate_json(data)
    return _bind(ws, plan, portable=True), sha256(data).hexdigest()


def _ids(program: EffectProgram, frame: int | None = None) -> dict[str, tuple[int, int | None]]:
    ids = {}
    for i, step in enumerate(program.steps):
        if isinstance(step, TemporalEffect):
            if frame is None or step.active(frame, program.frames):
                ids[step.id] = (i, None)
        elif isinstance(step, Effect):
            if frame is None or step.sample(frame, program.frames) is not None:
                ids[step.id] = (i, None)
        else:
            gates = {w.index: w for w in step.windows} if isinstance(step, WindowedStack) else {}
            for j in range(len(step.effects)):
                if frame is not None and j in gates and not gates[j].active(frame, program.frames):
                    continue
                ids[f"stack:{i}:{j}"] = (i, j)
    return ids


def _snapshot(run: Path, plan: ProgramSource) -> dict:
    path = run / "clip.effects.json"
    data = _payload(plan)
    with path.open("xb") as file:
        file.write(data)
    return {
        "path": str(path),
        "revision": sha256(data).hexdigest(),
        "order": list(_ids(plan.program)),
        "output_policy": _POLICY,
        "native_export": dict.fromkeys(_TARGETS, "unsupported"),
    }


def save(ws: Workspace, plan: ProgramSource, path: str, revision: str) -> dict:
    """Write a new immutable snapshot. Revisions replace the complete supplied plan."""
    if bool(path) != bool(revision):
        raise ValueError("Provide both path and revision to revise.")
    if path and _load(ws, path)[1] != revision:
        raise ValueError("Revision mismatch. Inspect the program before editing.")
    portable = _bind(ws, plan, portable=True)
    _payload(portable)
    result = _snapshot(ws.create_run("effects_" + uuid4().hex), portable)
    if path:
        result["parent"] = revision
    return result


def _digest(path: Path) -> str:
    """Hash a map without loading a whole video into memory."""
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _preset_files(ws: Workspace, program: EffectProgram) -> tuple[EffectProgram, dict[str, Path]]:
    files = {}
    names = {}

    def collect(name: str) -> str:
        if name not in names:
            src = ws.contained(ws.root / name)
            key = _digest(src) + src.suffix.lower()
            names[name] = key
            files[key] = src
        return names[name]

    return _map_paths(program, collect), files


def _resolve_files(ws: Workspace, folder: Path, program: EffectProgram) -> EffectProgram:
    """Resolve only verified sibling assets under the preset directory."""
    paths = {}

    def resolve(name: str) -> str:
        if name not in paths:
            candidate = folder / name
            path = ws.contained(candidate)
            if path != candidate or not path.is_file() or _digest(path) != path.stem:
                raise ValueError("Missing or modified preset map.")
            paths[name] = path.relative_to(ws.root).as_posix()
        return paths[name]

    return _map_paths(program, resolve)


def save_preset(ws: Workspace, path: str, revision: str, name: str, include_maps: bool = False) -> dict:
    """Snapshot the full program without workspace paths or video trim."""
    plan, actual = _load(ws, path)
    if actual != revision:
        raise ValueError("Revision mismatch. Inspect the program before saving.")
    program, files = _preset_files(ws, plan.program) if include_maps else (plan.program, {})
    version = "clipflow.preset/2" if files else "clipflow.preset/1"
    preset = EffectPreset(name=name, program=program, version=version)
    data = _payload(preset)
    from clipflow.application.mcp.visual_checks import program_check

    report = program_check(ws, sha256(data).hexdigest(), preset)
    dest = ws.create_run("preset_" + uuid4().hex) / "effect.preset.json"
    try:
        for key, source in files.items():
            asset = dest.parent / key
            with source.open("rb") as reader, asset.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
            if _digest(asset) != asset.stem:
                raise ValueError("Map changed while copying.")
        with dest.open("xb") as stream:
            stream.write(data)
    except Exception:
        shutil.rmtree(dest.parent, ignore_errors=True)
        raise
    return {
        "path": str(dest),
        "revision": sha256(data).hexdigest(),
        "name": name,
        "frames": plan.program.frames,
        "duplicate_check": report,
        **({"map_files": sorted(files)} if files else {}),
    }


def apply_preset(
    ws: Workspace,
    path: str,
    revision: str,
    preset: str,
    preset_revision: str,
    start: int,
    frames: int,
    prefix: str,
) -> dict:
    """Validate both revisions and persist the expanded destination only."""
    plan, actual = _load(ws, path)
    if actual != revision:
        raise ValueError("Revision mismatch. Inspect the destination before applying.")
    if preset.startswith("builtin:"):
        src = None
        data = builtin_payload(preset)
    else:
        src = ws.contained(ws.root / preset)
        if not src.name.endswith(".preset.json") or not src.is_file() or src.stat().st_size > _LIMIT:
            raise ValueError("Expected a workspace .preset.json file up to 8 MiB.")
        data = src.read_bytes()
    if sha256(data).hexdigest() != preset_revision:
        raise ValueError("Preset revision mismatch.")
    recipe = EffectPreset.model_validate_json(data)
    if src is not None and recipe.version == "clipflow.preset/2":
        resolved = _resolve_files(ws, src.parent, recipe.program)
        recipe = recipe.model_copy(update={"program": resolved})
    program = append_preset(plan.program, recipe, start, frames, prefix)
    result = save(ws, plan.model_copy(update={"program": program}), path, revision)
    return {**result, "preset_revision": preset_revision, "start": start, "end": start + frames}


def update(ws: Workspace, path: str, changes: list[Change], expected: str) -> dict:
    """Commit a validated edit batch to a new workspace snapshot."""
    plan, revision = _load(ws, path)
    if expected != revision:
        raise ValueError("Revision mismatch. Inspect the program before editing.")
    edited = revise_program(plan.program, changes, _ids(plan.program))
    return save(ws, plan.model_copy(update={"program": edited}), path, expected)


def inspect(ws: Workspace, path: str, frames: list[int]) -> dict:
    plan, revision = _load(ws, path)
    if len(frames) > 64 or any(type(f) is not int or not 0 <= f < plan.program.frames for f in frames):
        raise ValueError("Choose up to 64 valid output frames.")
    return {
        "revision": revision,
        "plan": plan.model_dump(mode="json", exclude_none=True),
        "order": list(_ids(plan.program)),
        "output_policy": _POLICY,
        "samples": [
            {"frame": f, "seconds": float(f / plan.program.rate.fps), "active": list(_ids(plan.program, f))}
            for f in frames
        ],
    }


def check(ws: Workspace, path: str) -> dict:
    plan, revision = _load(ws, path)
    return {
        "revision": revision,
        "output_policy": _POLICY,
        "frames": plan.program.frames,
        "scope": "Validated plan and local paths only. Decoding and per-frame curve limits are checked at render.",
        "targets": [
            {"target": t, "supported": False, "reason": "Mixed programs have no native writer."}
            for t in _TARGETS
        ],
        "local_profiles": ["preview", "ffv1", "prores"],
    }


def _pixels(rgb, program: EffectProgram, frame: int, maps, history=None):
    import numpy as np

    layer = np.empty((*rgb.shape[:2], 4), np.float32)
    layer[..., :3] = rgb
    layer[..., 3] = 1
    try:
        result = render_program(layer, program, frame, maps=maps, history=history)
        return np.clip(result[..., :3], 0, 1)
    finally:
        maps.finish_frame()


def render(ws: Workspace, path: str, profile: str) -> dict:
    from clipflow.rendering.animation_video import PROFILES, render_frames
    from clipflow.rendering.displace import MapReader
    from clipflow.rendering.temporal import FrameHistory

    plan, revision = _load(ws, path)
    bound = _bind(ws, plan, portable=False)
    run = ws.create_run("effects_" + uuid4().hex)
    destination = run / (profile + PROFILES[profile][0])
    with closing(MapReader()) as maps, closing(FrameHistory(bound.program)) as history:
        result = render_frames(
            Path(bound.video),
            destination,
            plan.clock(),
            profile,
            process=lambda rgb, frame: _pixels(rgb, bound.program, frame, maps, history),
        )
    return {**result, **_snapshot(run, plan), "source_revision": revision}


def _omit(program: EffectProgram, i: int, j: int | None) -> EffectProgram:
    steps = list(program.steps)
    if j is None:
        steps.pop(i)
    else:
        step = steps[i]
        effects = step.effects[:j] + step.effects[j + 1 :]
        changes = {"effects": effects}
        if isinstance(step, WindowedStack):
            changes["windows"] = tuple(
                w.model_copy(update={"index": w.index - 1}) if w.index > j else w
                for w in step.windows if w.index != j
            )
        steps[i] = step.model_copy(update=changes)
    return program.model_copy(update={"steps": tuple(steps)})


def review(ws: Workspace, path: str, frames: list[int], omit: list[str]) -> dict:
    import numpy as np

    from clipflow.rendering.animation_review import measure, review_frames, review_sequence
    from clipflow.rendering.displace import MapReader
    from clipflow.rendering.temporal import FrameHistory

    plan, revision = _load(ws, path)
    bound = _bind(ws, plan, portable=False)
    program = bound.program
    ids = _ids(program)
    if len(omit) > 4 or len(set(omit)) != len(omit) or any(k not in ids for k in omit):
        raise ValueError("Choose up to four distinct operation IDs from inspect_animation.")
    variants = {k: _omit(program, *ids[k]) for k in omit}

    histories = {}

    def compare(rgb, frame):
        with closing(MapReader()) as maps:
            if frame not in frames:
                for name, history in histories.items():
                    if frame in history.required:
                        _pixels(rgb, variants.get(name, program), frame, maps, history)
                return None
            full = _pixels(rgb, program, frame, maps, histories.get(None))
            rows = []
            for name, variant in variants.items():
                image = _pixels(rgb, variant, frame, maps, histories.get(name))
                rows.append(
                    {
                        "without": name,
                        "metrics": measure(image),
                        "mean_abs_change": float(np.mean(abs(full - image))),
                    }
                )
            return {
                "frame": frame,
                "active": list(_ids(program, frame)),
                "source": measure(rgb),
                "processed": measure(full),
                "mean_abs_change": float(np.mean(abs(full - rgb))),
                "ablations": rows,
            }

    if any(isinstance(s, TemporalEffect) and s.enabled and s.lookback() for s in program.steps):
        if not 1 <= len(frames) <= 12 or any(type(f) is not int or not 0 <= f < program.frames for f in frames):
            raise ValueError("Choose 1 to 12 valid output frames.")
        with ExitStack() as resources:
            required = set()
            for name, item in [(None, program), *variants.items()]:
                history = resources.enter_context(closing(FrameHistory(item, frames)))
                histories[name] = history
                required.update(history.required)
            rows = review_sequence(Path(bound.video), plan.clock(), frames, required, compare)
    else:
        rows = review_frames(Path(bound.video), plan.clock(), frames, compare)
    return {
        "frames": rows,
        "revision": revision,
        "note": "Each omission uses the same decoded RGB frame. Stack IDs are local to this revision.",
    }
