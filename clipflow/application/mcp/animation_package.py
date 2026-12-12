"""Deliver reviewed animation artifacts to editors without starting a host."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile

from clipflow.animation.edit import revision
from clipflow.animation.interchange import Editor, capcut_layout, check_samples, lut_option
from clipflow.animation.model import Animation, Effect, scalar
from clipflow.application.mcp.animation import _export, load_animation, snapshot
from clipflow.application.mcp.workspace import Workspace

_GUIDES = {
    "after_effects": "Run import.jsx via File > Scripts with the media online. Open the last ClipFlow composition.",
    "fusion": "Prepare a matching trim, rate and duration. For a direct MediaIn to MediaOut at frame zero, "
              "open the clip on Fusion and run the trusted attach.lua using Workspace > Console > Lua "
              "with dofile([[C:/path/to/attach.lua]]). Check the selected source first. "
              "Alternatively, at frame origin zero, drag animation.setting into "
              "Fusion and connect the group between MediaIn and MediaOut. Alternatively select the input and "
              "run animation.lua in a prepared composition. Verify color and timing before connecting.",
    "capcut": "placement.json is an STDraft layout patch for build_capcut_draft on a matching neutral segment. "
              "It is not a CapCut desktop project. Verify the media, aspect, tier and playback in the editor.",
}


def _cube(plan: Animation, path: Path) -> None:
    """Sample the complete static stack with red varying fastest."""
    import numpy as np

    from clipflow.rendering.animation import apply_animation

    if not lut_option(plan)["supported"]:
        raise ValueError("This plan cannot be represented by one static LUT.")
    axis = np.linspace(0, 1, 33, dtype=np.float32)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    samples = np.stack((r, g, b), axis=-1).reshape(33, -1, 3)
    rgb = apply_animation(samples, plan, 0).reshape(-1, 3)
    np.savetxt(path, rgb, fmt="%.8f", header="LUT_3D_SIZE 33", comments="")


def _relocate(workspace: Workspace, plan: Animation, directory: Path) -> Animation:
    """Keep the cut digest and use portable sibling paths for the packaged workspace."""
    video = workspace.video(plan.video, allow_generated=True)
    name = "media" + video.suffix.lower()
    shutil.copyfile(video, directory / name)
    cut = plan.cut
    if cut:
        path = workspace.contained(workspace.root / cut.plan)
        shutil.copyfile(path, directory / "edit.json")
        cut = cut.model_copy(update={"plan": "edit.json"})
    return plan.model_copy(update={"video": name, "cut": cut})


def _layers(source: Path, folder: Path, plan: Animation) -> dict:
    """Keep the final stage's blend editable over an aligned lower render."""
    from clipflow.rendering.animation_video import render_video

    *prefix, last = [e for e in plan.effects if e.enabled]
    lower = plan.model_copy(update={"effects": tuple(prefix)})
    upper = plan.model_copy(update={"effects": (*prefix, last.model_copy(update={"mix": 1.0}))})
    render_video(source, folder / "base.mp4", lower)
    render_video(source, folder / "overlay.mp4", upper, include_audio=False)
    # The upper video matches the lower one outside the effect interval.
    blend = Effect(id="strength", kind="opacity", start=last.start, end=last.end, params={"value": last.mix})
    controls = Animation(video="overlay.mp4", frames=plan.frames, rate=plan.rate, effects=[blend])
    (folder / "overlay.animation.json").write_text(controls.model_dump_json(indent=2), encoding="utf8")
    end = last.end or plan.frames
    with (folder / "opacity.csv").open("w", encoding="ascii") as csv:
        csv.write("frame,opacity\n")
        for frame in range(plan.frames):
            value = scalar(last.mix, (frame-last.start)/(end-last.start)) if last.start <= frame < end else 1.0
            csv.write(f"{frame},{value:.9f}\n")
    info = {"effect": last.id, "baked_prefix": [e.id for e in prefix], "editable": ["opacity"]}
    try:
        layout, metrics = capcut_layout(controls, blend)
    except ValueError as exc:
        info["layout_issue"] = str(exc)
    else:
        info["metrics"] = metrics
        (folder / "overlay-layout.json").write_text(json.dumps(layout, indent=2), encoding="utf8")
    return info


def package(workspace: Workspace, path: str, expected: str, target: Editor, allow_approximation: bool,
            include_video: bool, include_source: bool, include_layers: bool = False) -> dict:
    """Keep native, LUT and flattened routes independent and explicit."""
    if target not in _GUIDES:
        raise ValueError("Expected an editor target.")
    plan = load_animation(workspace, path)
    if revision(plan) != expected:
        raise ValueError("Revision mismatch. Check the animation again.")
    check_samples(plan)
    if include_layers and not any(e.enabled for e in plan.effects):
        raise ValueError("Layer export requires at least one enabled effect.")
    export = _export(workspace, plan, target, allow_approximation)
    run = workspace.create_run("animation_package_" + uuid4().hex)
    folder = run / "bundle"
    folder.mkdir()
    portable = _relocate(workspace, plan, folder) if include_source else plan
    saved = snapshot(folder, portable)
    routes = []
    instructions = ["ClipFlow / " + target, f"{plan.frames} frames at {plan.rate.fps} fps. "
                    f"Source trim starts at {plan.source_start} s.",
                    "Choose ONE route. Applying effects to result.mp4 a second time changes the look.",
                    "Open this directory as the ClipFlow workspace." if include_source else
                    "Keep the original ClipFlow workspace and source paths available."]
    if export["status"] == "written":
        for field in ("artifact", "zero_origin_setting", "attach_script"):
            if field not in export:
                continue
            src = Path(export[field])
            if include_source and src.suffix == ".jsx":
                from clipflow.animation.after_effects import jsx

                (folder / src.name).write_text(jsx(portable, Path(portable.video), relative=True), encoding="utf-8")
            else:
                shutil.copyfile(src, folder / src.name)
        routes.append("layout_patch" if target == "capcut" else "editor_files")
        instructions.append(_GUIDES[target])
    else:
        instructions.append("Editor files omitted. See report.json for the exact reason.")
    lut = lut_option(plan)
    if allow_approximation and lut["supported"]:
        _cube(plan, folder / "look.cube")
        routes.append("lut")
        instructions.append("Import look.cube onto the original trim at full intensity. " + lut["note"])
    if include_video:
        from clipflow.rendering.animation_video import render_video

        render_video(workspace.video(plan.video, allow_generated=True), folder / "result.mp4", plan)
        routes.append("video")
        instructions.append("Import result.mp4 directly. Effects are flattened over black. Keep the recipe to revise.")
    layers = None
    if include_layers:
        layers = _layers(workspace.video(plan.video, allow_generated=True), folder, plan)
        routes.append("layers")
        instructions.append("Align base.mp4 on V1 and silent overlay.mp4 on V2 at zero with normal blending. "
                            "Set V2 opacity using opacity.csv (0 to 1) or use overlay.animation.json with "
                            "build_capcut_draft on the neutral top segment in this folder's workspace. "
                            "Only the final effect strength is editable. Earlier effects are in both clips. "
                            "Regenerate both if earlier stages change. Compression and host blending may differ.")
    data = {"revision": expected, "bundle_revision": saved["revision"], "target": target, "layers": layers,
            "native_status": export["status"], "report": export["report"], "lut": lut,
            "source_included": include_source, "delivery": routes}
    (folder / "report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (folder / "README.txt").write_text("\n\n".join(instructions) + "\n", encoding="utf-8")
    archive = run / "clipflow.zip"
    with ZipFile(archive, "x") as z:
        for file in sorted(folder.iterdir()):
            z.write(file, file.name)
    return {**data, "archive": str(archive), "directory": str(folder),
            "status": "written" if routes else "recipe_only"}
