"""Apply revision-scoped parameter edits to a mixed timeline."""

from typing import Any

from clipflow.core.contracts.animation import Animation, Effect
from clipflow.core.contracts.effects.effect_stack import OperationWindow, WindowedStack
from clipflow.core.contracts.effects.lights import LIGHT_CONTROLS, LightEffect
from clipflow.core.contracts.effects.temporal import FIXED, TEMPORAL_CONTROLS, TemporalEffect
from clipflow.picture.animation.edit import Change, edit_curve, revise
from clipflow.picture.effects.programs.program import EffectProgram


def _edit_stack(stack, index: int, change: Change, frames: int) -> WindowedStack:
    controls = {w.index: w for w in getattr(stack, "windows", ())}
    window = controls.get(index, OperationWindow(index=index))
    op = stack.effects[index]
    fields = op.model_dump()
    gate = window.model_dump()
    light = isinstance(op, LightEffect)
    args = fields["params"] if light else fields
    if change.op == "update":
        patch = dict(change.fields)
        params = patch.pop("params", {})
        if set(patch) - {"start", "end", "enabled", "mix", "mask"} or not isinstance(params, dict):
            raise ValueError("Use start, end, enabled, mix, mask or params for a stack update.")
        gate.update(patch)
        for name, value in params.items():
            if name == "kind" or name not in (LIGHT_CONTROLS[op.kind] if light else type(op).model_fields):
                raise ValueError(f"Unknown {op.kind} parameter {name}.")
            if value is None:
                args.pop(name, None)
            else:
                args[name] = value
    else:
        key = change.key
        assert key is not None  # Key operations carry one.
        name = key.parameter
        if name == "mix":
            target, old = gate, window.mix
        elif name.startswith("mask.") and window.mask:
            name = name[5:]
            if name not in ("width", "height", "center_x", "center_y", "angle_deg", "feather"):
                raise ValueError("Unknown animated mask parameter.")
            target, old = gate["mask"], getattr(window.mask, name)
        elif light and name in LIGHT_CONTROLS[op.kind]:
            target, old = args, op.params.get(name, LIGHT_CONTROLS[op.kind][name].default)
        elif not light and name in fields and name != "kind":
            target, old = args, getattr(op, name)
        else:
            raise ValueError(f"Unknown animated parameter {name}.")
        target[name] = edit_curve(old, key, (window.end or frames) - window.start, change.op == "unkey")
    controls[index] = OperationWindow.model_validate(gate)
    effects = list(stack.effects)
    effects[index] = type(op).model_validate(fields)
    return WindowedStack(effects=tuple(effects), motion_blur=stack.motion_blur, windows=tuple(controls.values()))


def _reorder(stack, labels, change, index):
    """Keep original IDs attached to operations while destinations use current positions."""
    windows = {w.index: w for w in getattr(stack, "windows", ())}
    rows = [(op, windows.get(j)) for j, op in enumerate(stack.effects)]
    if change.op == "add":
        fields = change.fields
        if "copy_from" in fields:
            source = fields["copy_from"]
            if len(fields) != 1 or not isinstance(source, str) or source not in labels:
                raise ValueError("Copy from a remaining original ID in the same stack.")
            op, window = rows[labels.index(source)]
            row = (op.model_copy(deep=True), window)
        else:
            row = (fields, None)
        label = None
    else:
        row = rows.pop(index)
        label = labels.pop(index)
    if change.op != "remove":
        target = len(rows) if change.index is None else change.index
        if target > len(rows):
            raise ValueError("Stack destination outside the group.")
        rows.insert(target, row)
        labels.insert(target, label)
    effects = tuple(op for op, _ in rows)
    if not isinstance(stack, WindowedStack):
        return type(stack)(effects=effects, motion_blur=stack.motion_blur)
    return WindowedStack(
        effects=effects,
        motion_blur=stack.motion_blur,
        windows=tuple(w.model_copy(update={"index": j}) for j, (_, w) in enumerate(rows) if w),
    )


def _edit_time(step: TemporalEffect, change: Change, frames: int) -> TemporalEffect:
    """Patch scalar timing controls while retaining interval and revision checks."""
    data = step.model_dump()
    if change.op == "update":
        patch = dict(change.fields)
        params = patch.pop("params", {})
        if not isinstance(params, dict) or set(params) - set(TEMPORAL_CONTROLS[step.kind]):
            raise ValueError("Invalid temporal parameters.")
        data.update(patch)
        data["params"] = {k: v for k, v in {**step.params, **params}.items() if v is not None}
    elif change.key:
        key = change.key
        name = key.parameter
        if name == "mix":
            target, old = data, step.mix
        elif name in TEMPORAL_CONTROLS[step.kind] and name not in FIXED:
            target = data["params"]
            old = step.params.get(name, TEMPORAL_CONTROLS[step.kind][name].default)
        else:
            raise ValueError("Choose an animated temporal control.")
        target[name] = edit_curve(old, key, (step.end or frames) - step.start, change.op == "unkey")
    else:
        raise ValueError("Use save_effect_program to restructure top-level steps.")
    return TemporalEffect.model_validate(data)


def revise_program(program: EffectProgram, changes: list[Change], ids: dict) -> EffectProgram:
    """Resolve IDs against the input revision throughout a sequential batch."""
    if not changes:
        raise ValueError("At least one program change is required.")
    steps: list[Any] = list(program.steps)
    groups = {f"stack:{i}": i for i, item in enumerate(steps) if not isinstance(item, (Effect, TemporalEffect))}
    labels = {i: [f"stack:{i}:{j}" for j in range(len(steps[i].effects))] for i in groups.values()}
    for change in changes:
        if change.op == "add":
            if change.id not in groups:
                raise ValueError("Add to an existing stack:i group.")
            i = groups[change.id]
            steps[i] = _reorder(steps[i], labels[i], change, None)
            continue
        if change.id not in ids:
            raise ValueError("Unknown operation ID in this revision.")
        i, _ = ids[change.id]
        if isinstance(steps[i], TemporalEffect):
            steps[i] = _edit_time(steps[i], change, program.frames)
            continue
        if isinstance(steps[i], Effect):
            if change.op in ("remove", "move"):
                raise ValueError("Use save_effect_program to restructure top-level steps.")
            animation = Animation(
                video="program", frames=program.frames, rate=program.rate, effects=(steps[i],)
            )
            steps[i] = revise(animation, [change]).effects[0]
            continue
        if change.id not in labels[i]:
            raise ValueError("Operation already removed in this batch.")
        j = labels[i].index(change.id)
        if change.op in ("remove", "move"):
            steps[i] = _reorder(steps[i], labels[i], change, j)
        else:
            steps[i] = _edit_stack(steps[i], j, change, program.frames)
    return EffectProgram(frames=program.frames, rate=program.rate, steps=tuple(steps))
