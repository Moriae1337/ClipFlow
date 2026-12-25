"""Find active project layers and joins and extract revision-checked recipes."""

from hashlib import sha256
from math import floor

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from clipflow.core.contracts.effects.layer_effects import Opacity
from clipflow.picture.effects.custom_recipes import Snapshot, detached_body, save_custom


class EffectsAt(BaseModel):
    """Inspect a project or timed edit JSON at preview seconds or an exact zero-based frame."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    plan: str = Field(min_length=1)
    seconds: float | None = Field(default=None, ge=0)
    frame: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def one_clock(self):
        if (self.seconds is None) == (self.frame is None):
            raise ValueError("Specify either seconds or frame.")
        return self


class ExtractRecipe(BaseModel):
    """Save a local recipe by layer_id or zero-based after_clip from effects_at."""

    model_config = ConfigDict(extra="forbid", strict=True)
    plan: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    frame: int = Field(ge=0)
    layer_id: str | None = Field(default=None, min_length=1)
    after_clip: int | None = Field(default=None, ge=0)
    name: str = Field(min_length=1, max_length=100, pattern=r"\S")

    @model_validator(mode="after")
    def one_target(self):
        if (self.layer_id is None) == (self.after_clip is None):
            raise ValueError("Choose either layer_id or after_clip.")
        return self


def _active(plan, frame):
    return [
        layer
        for layer in plan.layers
        if layer.enabled and layer.start_frame <= frame < layer.start_frame + layer.duration_frames
    ]


def _reason(layer, fps):
    if not layer.adjustment:
        return "Source or group layer requires its own inputs."
    if layer.mask or layer.include_mask or layer.exclude_mask or layer.track_matte:
        return "Keep the layer mask or matte with the project."
    if layer.grade or layer.opacity != Opacity():
        return "A stack alone would omit layer grading or opacity."
    if not layer.effects.effects or not 3 <= layer.duration_frames <= 108000:
        return "Expected a nonempty stack lasting 3 to 108000 frames."
    try:
        Snapshot(
            name="Preview",
            fps=fps,
            transition=dict(
                duration_frames=layer.duration_frames,
                post=layer.effects.model_dump(mode="json", exclude_none=True),
            ),
        )
    except ValueError:
        return "Stack requires external assets or unsupported recipe settings."
    return None


def _joins(plan, frame):
    """Use the same output windows as final rendering, including beat shifts."""
    if plan.edit.transitions and plan.edit.transition_fps != plan.fps:
        raise ValueError("Transition fps mismatch.")
    for step, window in zip(plan.edit.transitions, plan.edit.transition_windows()):
        if window.start <= frame < window.end:
            yield step, window


def _join_info(step, window, fps):
    try:
        Snapshot(name="Preview", fps=fps, transition=detached_body(step))
        reason = None
    except ValidationError as exc:
        reason = exc.errors()[0]["msg"]
    operations = {
        side: [op.kind for op in stack.effects]
        for side in ("outgoing", "incoming", "post")
        if (stack := getattr(step, side)) and stack.effects
    }
    composite = step.surface or step.wipe
    return dict(
        after_clip=step.after_clip,
        start_frame=window.start,
        cut_frame=window.cut,
        duration_frames=step.duration_frames,
        mode=step.mode,
        effects=operations,
        composite=composite.kind if composite else step.blend_mode,
        **({"wipe": step.wipe.kind} if step.wipe and step.surface else {}),
        **({"matte_mode": step.track_matte.mode} if step.track_matte else {}),
        **({"light_wrap": True} if step.light_wrap else {}),
        **({"blend_mode": step.blend_mode} if composite and step.blend_mode != "normal" else {}),
        placements=list(step.usage.placements),
        extractable=reason is None,
        **({"reason": reason} if reason else {}),
    )


def project_effects(ws, request):
    """Inspect the plan or save a selected layer or join after verifying its revision."""
    from clipflow.editing.project.project_render import load_project_plan

    plan = load_project_plan(ws, request.plan, allow_edit_snapshot=True)
    revision = sha256(plan.model_dump_json().encode()).hexdigest()
    frame = request.frame if request.frame is not None else floor(request.seconds * plan.fps)
    layers = _active(plan, frame)
    if isinstance(request, ExtractRecipe):
        if revision != request.revision:
            raise ValueError("Project changed. Run effects_at again.")
        if request.after_clip is not None:
            for step, _ in _joins(plan, frame):
                if step.after_clip == request.after_clip:
                    return save_custom(
                        ws, request.name, plan.fps, step.model_dump(mode="json"), None, None, None, False
                    )
            raise ValueError("Select an active transition at this frame.")
        selected = [layer for layer in layers if layer.id == request.layer_id]
        if len(selected) != 1:
            raise ValueError("Select one unambiguous active layer.")
        layer = selected[0]
        reason = _reason(layer, plan.fps)
        if reason:
            raise ValueError(reason)
        return save_custom(
            ws,
            request.name,
            plan.fps,
            None,
            layer.effects.model_dump(mode="json", exclude_none=True),
            layer.duration_frames,
            None,
            False,
        )

    rows = []
    for layer in layers:
        reason = _reason(layer, plan.fps)
        if sum(other.id == layer.id for other in layers) > 1:
            reason = "Ambiguous active layer ID."
        rows.append(
            dict(
                layer_id=layer.id,
                start_frame=layer.start_frame,
                duration_frames=layer.duration_frames,
                effects=[op.kind for op in layer.effects.effects],
                extractable=reason is None,
                **({"reason": reason} if reason else {}),
            )
        )
    grades = [
        i
        for i, grade in enumerate(plan.adjustments)
        if grade.start <= frame and (grade.end is None or frame < grade.end)
    ]
    return dict(
        plan=request.plan,
        revision=revision,
        frame=frame,
        fps=plan.fps,
        layers=rows,
        transitions=[_join_info(step, window, plan.fps) for step, window in _joins(plan, frame)],
        adjustment_indices=grades,
        lut=bool(plan.lut),
        scope="Top-level layers, joins and global grades. Excludes baked pixels and animation.",
    )
