"""Place editable effect windows on a project timeline."""

import json
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.effect_stack import EffectGraph, EffectStack
from clipflow.core.contracts.effects.layer_effects import Opacity
from clipflow.core.contracts.layer import VisualLayer
from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.core.files import write_json_atomic
from clipflow.editing.project.project_render import load_project_plan
from clipflow.picture.effects.python.runtime import prepare_python
from clipflow.picture.rendering.frame_timeline import timeline_video_parts


class BatchAdjustment(BaseModel):
    """Target cuts after zero-based clip indices, whole clips or absolute music seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    plan: str
    layer_id: str = Field(min_length=1, pattern=r"\S")
    effects: EffectStack
    target: Literal["all_cuts", "cuts", "clips", "beats"]
    indices: list[StrictInt] = Field(default_factory=list, max_length=512)
    beat_times: list[float] = Field(default_factory=list, max_length=512)
    before_frames: StrictInt = Field(default=0, ge=0)
    after_frames: StrictInt = Field(default=0, ge=0)
    opacity: float | ScalarCurve = 1.0
    blend_mode: Literal["normal", "screen"] = "normal"


def _windows(plan, request):
    parts, total = timeline_video_parts(plan.edit, plan.fps)
    clips, cuts = {}, {}
    cursor, previous = 0, None
    for part in parts:
        index = part.input_index
        if index is not None:
            clips[index] = (cursor, cursor + part.frame_count)
            if previous is not None:
                cuts[previous] = cursor
        cursor += part.frame_count
        previous = index
    target = request.target
    indices = request.indices
    if bool(indices) != (target in {"cuts", "clips"}) or len(set(indices)) != len(indices):
        raise ValueError("Supply distinct indices only for cuts or clips.")
    if bool(request.beat_times) != (target == "beats"):
        raise ValueError("Supply beat_times only for beats.")
    before, after = request.before_frames, request.after_frames
    if target == "clips":
        if before or after or not set(indices) <= clips.keys():
            raise ValueError("Use existing clip indices without frame offsets.")
        return sorted(clips[i] for i in indices), total
    if before + after == 0:
        raise ValueError("Specify a nonempty before_frames or after_frames window.")
    if target == "beats":
        if any(not plan.edit.music_start <= t < plan.edit.music_end for t in request.beat_times):
            raise ValueError("Beat outside the music window.")
        anchors = [preview_frame(t, plan.edit.music_start, plan.fps) for t in request.beat_times]
    else:
        if not set(indices) <= cuts.keys():
            raise ValueError("Select indices followed immediately by another clip.")
        anchors = [cuts[i] for i in indices] if indices else list(cuts.values())
    if not 1 <= len(anchors) <= 512 or len(set(anchors)) != len(anchors) or max(anchors) >= total:
        raise ValueError("Expected 1 to 512 distinct anchors on the project frame grid.")
    return [(max(0, frame - before), min(total, frame + after)) for frame in sorted(anchors)], total


def _stack(request):
    stack = request.effects
    if not stack.effects:
        raise ValueError("Supply a nonempty effect stack.")
    if request.blend_mode == "normal":
        return stack
    nodes = []
    source = "input"
    for i, op in enumerate(stack.effects):
        if isinstance(op, EffectGraph):
            raise ValueError("Use a screen merge inside the existing graph.")
        nodes.append(dict(kind="apply", id=f"fx{i}", source=source, effect=op))
        source = f"fx{i}"
    nodes.append(dict(kind="merge", id="result", background="input", foreground=source, blend_mode="screen"))
    return EffectStack(effects=(EffectGraph(nodes=nodes),), motion_blur=stack.motion_blur)


def apply_batch(ws, request):
    """Save a fresh project with one named adjustment per window."""
    plan = load_project_plan(ws, request.plan, allow_edit_snapshot=True)
    windows, total = _windows(plan, request)
    stack = _stack(request)
    opacity = Opacity(value=request.opacity)
    layers = list(plan.layers)
    ids = {"base", *(layer.id for layer in layers)}
    rows = []
    for i, (start, end) in enumerate(windows):
        name = f"{request.layer_id}-{i + 1}"
        if name in ids:
            raise ValueError(f"Duplicate layer ID {name}. Choose another layer_id.")
        row = dict(id=name, start_frame=start, duration_frames=end - start)
        layers.append(VisualLayer(**row, source_id="@adjustment", adjustment=True, effects=stack, opacity=opacity))
        rows.append(row)
    Composition(id="batch", width=plan.width, height=plan.height, fps_num=plan.fps,
                duration_frames=total, layers=layers)
    updated = ProjectPlan.model_validate({**plan.model_dump(), "layers": layers})
    prepare_python(ws, updated, plan.fps)
    data = updated.model_dump(mode="json")
    if len(json.dumps(data, indent=2)) >= 16 * 1024 * 1024:
        raise ValueError("Project exceeds 16 MiB.")
    path = ws.create_run("project-" + uuid4().hex) / "project.json"
    write_json_atomic(path, data, overwrite=False)
    overlaps = sum(right[0] < left[1] for left, right in zip(windows, windows[1:]))
    return dict(plan=path.relative_to(ws.root).as_posix(), layers=rows, overlaps=overlaps)
