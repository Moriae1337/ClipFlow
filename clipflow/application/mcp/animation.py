"""Persist immutable animation snapshots within the configured MCP workspace."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from clipflow.animation.edit import Change, revise, revision
from clipflow.animation.interchange import (
    TARGETS,
    Editor,
    Target,
    capcut_layout,
    check_samples,
    lut_option,
    prefix_option,
    preflight,
)
from clipflow.animation.model import Animation
from clipflow.application.mcp import effect_program
from clipflow.application.mcp.animation_cut import Placement, bind_cut, verify_cut
from clipflow.application.mcp.workspace import Workspace


def load_animation(workspace: Workspace, path: str) -> Animation:
    source = workspace.contained(workspace.root / path)
    if not source.name.endswith(".animation.json") or not source.is_file():
        raise ValueError("Expected an existing workspace .animation.json file.")
    if source.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Animation JSON exceeds 8 MiB.")
    plan = Animation.model_validate_json(source.read_bytes())
    workspace.video(plan.video, allow_generated=True)
    verify_cut(workspace, plan)
    return plan


def snapshot(directory: Path, plan: Animation) -> dict:
    path = directory / "clip.animation.json"
    payload = plan.model_dump_json(indent=2, exclude_none=True).encode()
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError("Animation JSON exceeds 8 MiB.")
    with path.open("xb") as output:
        output.write(payload)
    return {"path": str(path), "revision": revision(plan), "order": [e.id for e in plan.effects]}


def save_animation(workspace: Workspace, plan: Animation) -> dict:
    source = workspace.video(plan.video, allow_generated=True)
    verify_cut(workspace, plan)
    portable = plan.model_copy(update={"video": source.relative_to(workspace.root).as_posix()})
    return snapshot(workspace.create_run("animation_" + uuid4().hex), portable)


def animate_cut(workspace: Workspace, video: str, edit_plan: str, placements: list[Placement], fps: int) -> dict:
    plan = bind_cut(workspace, video, edit_plan, placements, fps)
    return {**save_animation(workspace, plan), "shots": [s.model_dump() for s in plan.cut.shots],
            "base": "Existing rendered cut. Verify the preview matches the edit content."}


def recipe(workspace: Workspace, frames: int, preset: str, path: str, start: int, prefix: str) -> dict:
    from clipflow.animation.recipes import expand, transfer

    if bool(preset) == bool(path):
        raise ValueError("Supply one preset name or one animation path.")
    if path:
        source = load_animation(workspace, path)
        effects = transfer(source.effects, source.frames, start, frames, prefix)
    else:
        effects = expand(preset, start, frames, prefix)
    rows = [e.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for e in effects]
    return {"effects": rows, "changes": [
        {"op": "add", "id": row["id"], "fields": {k: v for k, v in row.items() if k != "id"}} for row in rows
    ], "start": start, "end": start + frames}


def update_animation(workspace: Workspace, path: str, changes: list[Change], expected: str) -> dict:
    if path.endswith(".effects.json"):
        return effect_program.update(workspace, path, changes, expected)
    plan = load_animation(workspace, path)
    if revision(plan) != expected:
        raise ValueError("Revision mismatch. Inspect the animation before editing.")
    if not changes:
        raise ValueError("At least one change is required.")
    result = save_animation(workspace, revise(plan, changes))
    return {**result, "parent": expected}


def inspect_animation(workspace: Workspace, path: str, frames: list[int]) -> dict:
    if path.endswith(".effects.json"):
        return effect_program.inspect(workspace, path, frames)
    plan = load_animation(workspace, path)
    if len(frames) > 64:
        raise ValueError("Inspect up to 64 output frames at once.")
    return {"revision": revision(plan), "plan": plan.model_dump(mode="json", exclude_none=True),
            "samples": [{"frame": i, "seconds": float(i / plan.rate.fps), "active": plan.sample(i)}
                        for i in frames]}


def preview_animation(workspace: Workspace, path: str, profile: str = "preview") -> dict:
    from clipflow.rendering.animation_video import PROFILES, render_video

    if path.endswith(".effects.json"):
        return effect_program.render(workspace, path, profile)
    plan = load_animation(workspace, path)
    source = workspace.video(plan.video, allow_generated=True)
    if profile not in PROFILES:
        raise ValueError("Unknown render profile.")
    run = workspace.create_run("animation_" + profile + "_" + uuid4().hex)
    result = render_video(source, run / (profile + PROFILES[profile][0]), plan, profile)
    return {**result, **snapshot(run, plan)}


def review_animation(workspace: Workspace, path: str, frames: list[int], omit: list[str]) -> dict:
    from clipflow.rendering.animation_review import review

    if path.endswith(".effects.json"):
        return effect_program.review(workspace, path, frames, omit)
    plan = load_animation(workspace, path)
    source = workspace.video(plan.video, allow_generated=True)
    return {**review(source, plan, frames, omit), "revision": revision(plan)}


def check_animation(workspace: Workspace, path: str) -> dict:
    """Check frame samples and every registered export before saving anything."""
    if path.endswith(".effects.json"):
        return effect_program.check(workspace, path)
    plan = load_animation(workspace, path)
    check_samples(plan)
    options = []
    for target in ("after_effects", "fusion", "capcut"):
        previous = None
        for allow in (False, True):
            option = prefix_option(plan, target, allow)
            if option and option["through_id"] != previous:
                options.append({"target": target, **option})
                previous = option["through_id"]
    return {"revision": revision(plan), "targets": [preflight(plan, name) for name in TARGETS],
            "prefix_options": options, "lut": lut_option(plan)}


def bake_prefix(workspace: Workspace, path: str, expected: str, target: Editor,
                through_id: str, allow_approximation: bool) -> dict:
    """Bake only the reviewed prefix and retain both recipes with the new base."""
    from clipflow.rendering.animation_video import render_video

    plan = load_animation(workspace, path)
    if revision(plan) != expected:
        raise ValueError("Revision mismatch. Check the animation again.")
    check_samples(plan)
    option = prefix_option(plan, target, allow_approximation)
    if not option or option["through_id"] != through_id:
        raise ValueError("No matching prefix option. Run check_animation first.")
    count = next(i + 1 for i, e in enumerate(plan.effects) if e.id == through_id)
    run = workspace.create_run("animation_prefix_" + uuid4().hex)
    base = run / "base.mov"
    suffix = plan.model_copy(update={"video": base.relative_to(workspace.root).as_posix(),
                                     "source_start": 0, "cut": None, "effects": plan.effects[count:]})
    saved = run / "original"
    saved.mkdir()
    original = snapshot(saved, plan)
    result = render_video(workspace.video(plan.video, allow_generated=True), base,
                          plan.model_copy(update={"effects": plan.effects[:count]}), "prores")
    return {**result, **snapshot(run, suffix), "original": original, "option": option,
            "report": preflight(suffix, target)}


def export_animation(workspace: Workspace, path: str, target: Target, allow_approximation: bool) -> dict:
    """Write a new editor artifact only after checking its complete operation stack."""
    plan = load_animation(workspace, path)
    check_samples(plan)
    return _export(workspace, plan, target, allow_approximation)


def _export(workspace: Workspace, plan: Animation, target: Target, allow_approximation: bool) -> dict:
    import json

    from clipflow.animation.after_effects import jsx
    from clipflow.animation.fusion import attach_script, lua, setting

    report = preflight(plan, target)
    result = {"report": report, "revision": revision(plan)}
    if not report["supported"]:
        return {**result, "status": "unsupported"}
    if not allow_approximation and any(row["mode"] == "approximate" for row in report["effects"]):
        return {**result, "status": "approximation_required"}
    if target == "preview":
        return {**result, "status": "use_preview_animation"}
    if target == "after_effects":
        filename = "import.jsx"
        content = jsx(plan, workspace.video(plan.video, allow_generated=True))
    elif target == "fusion":
        filename = "animation.lua"
        content = lua(plan)
    elif target == "otio":
        from clipflow.animation.otio import timeline
        from clipflow.rendering.animation_video import has_audio

        source = workspace.video(plan.video, allow_generated=True)
        filename = "animation.otio"
        content = json.dumps(timeline(plan, source.as_uri(), has_audio(source)), indent=2)
    elif target == "capcut":
        layout = {}
        for effect in plan.effects:
            if effect.enabled:
                layout.update(capcut_layout(plan, effect)[0])
        filename = "placement.json"
        content = json.dumps({"layout": layout, "duration_ms": round(1000 * plan.frames / plan.rate.fps),
                              "source_start_ms": round(1000 * plan.source_start)}, indent=2)
    run = workspace.create_run("animation_export_" + uuid4().hex)
    artifact = run / filename
    artifact.write_text(content, encoding="utf-8")
    if target == "fusion":
        group = run / "animation.setting"
        group.write_text(setting(plan), encoding="utf-8")
        result["zero_origin_setting"] = str(group)
        if any(e.enabled for e in plan.effects):
            attach = run / "attach.lua"
            attach.write_text(attach_script(plan), encoding="utf-8")
            result["attach_script"] = str(attach)
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {**result, **snapshot(run, plan), "status": "written", "artifact": str(artifact)}


def import_animation(workspace: Workspace, path: str) -> dict:
    """Read inert OTIO data only, resolving media against workspace-relative metadata."""
    import json

    from clipflow.animation.otio import read_timeline

    source = workspace.contained(workspace.root / path)
    if source.suffix != ".otio" or not source.is_file() or source.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Expected a workspace .otio file up to 32 MiB.")
    plan = read_timeline(json.loads(source.read_bytes()))
    check_samples(plan)
    return save_animation(workspace, plan)
