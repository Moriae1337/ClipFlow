"""Apply validated, non-destructive changes to an ordered animation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

from pydantic import Field, StrictFloat, StrictInt, model_validator

from clipflow.core.contracts.animation import CONTROLS, Animation, Effect, Record
from clipflow.core.contracts.scalar_curve import ScalarCurve


class KeyEdit(Record):
    """Insert or replace a key in local output frames, including the end boundary."""

    parameter: str
    frame: StrictInt = Field(ge=0)
    value: Optional[StrictFloat] = None
    ease: Optional[Literal["linear", "hold", "smooth", "ease_in", "ease_out"]] = None


class Change(Record):
    """Edit an effect by stable ID. A parameter curve is replaced as one value."""

    op: Literal["add", "update", "remove", "move", "key", "unkey"]
    id: str
    fields: dict = Field(default_factory=dict)
    index: Optional[StrictInt] = Field(default=None, ge=0)
    key: Optional[KeyEdit] = None

    @model_validator(mode="after")
    def validate_fields(self) -> Change:
        if "id" in self.fields or (self.op == "update" and "kind" in self.fields):
            raise ValueError("ID and kind cannot change in place.")
        if self.op in ("add", "update") and not self.fields:
            raise ValueError("Supply fields to add or update.")
        if self.op not in ("add", "update") and self.fields:
            raise ValueError("Only add and update take fields.")
        if (self.op in ("key", "unkey")) != (self.key is not None):
            raise ValueError("Specify key only with key or unkey operations.")
        if self.op == "unkey" and self.key is not None and (self.key.value is not None or self.key.ease):
            raise ValueError("Unkey takes only a parameter and frame.")
        if self.op == "move" and self.index is None:
            raise ValueError("Move needs a destination index.")
        if self.index is not None and self.op not in ("move", "add"):
            raise ValueError("Only move or add accepts an index.")
        return self


def _edit_key(effect: Effect, key: KeyEdit, frames: int, remove: bool) -> Effect:
    length = (effect.end or frames) - effect.start
    if key.frame > length:
        raise ValueError("Key outside the local effect interval.")
    name = key.parameter
    data = effect.model_dump()
    if name == "mix":
        target, old = data, effect.mix
    elif name.startswith("mask.") and effect.mask:
        name = name[5:]
        if name not in ("width", "height", "center_x", "center_y", "angle_deg", "feather"):
            raise ValueError("Unknown animated mask parameter.")
        target, old = data["mask"], getattr(effect.mask, name)
    elif name in CONTROLS[effect.kind]:
        target = data["params"]
        old = effect.params.get(name, CONTROLS[effect.kind][name].default)
    else:
        raise ValueError(f"Unknown animated parameter {name}.")
    target[name] = edit_curve(old, key, length, remove)
    return Effect.model_validate(data)


def edit_curve(old: float | ScalarCurve, key: KeyEdit, length: int, remove: bool) -> dict:
    """Apply one local-frame edit to a scalar or curve, including the end boundary."""
    if length <= 0 or key.frame > length:
        raise ValueError("Key outside the local effect interval.")
    if type(old) not in (int, float) and not isinstance(old, ScalarCurve):
        raise ValueError("Choose an animated scalar control.")
    at = key.frame / length
    points: list[dict[str, Any]] = ([k.model_dump() for k in old.keys] if isinstance(old, ScalarCurve)
              else [{"at": 0, "value": old}, {"at": 1, "value": old}])
    i = next(j for j, p in enumerate(points) if p["at"] >= at)
    exists = points[i]["at"] == at
    if remove:
        if not exists or at in (0, 1):
            raise ValueError("Only existing interior keys can be removed.")
        points.pop(i)
        if points[i-1].get("hold"):
            points[i]["incoming"] = None
    else:
        if not exists:
            if key.value is None:
                raise ValueError("Supply a value to insert a key.")
            points.insert(i, {"at": at, "hold": points[i-1].get("hold", False)})
        if key.value is not None:
            points[i]["value"] = key.value
        elif not key.ease:
            raise ValueError("Supply a value or easing.")
        if key.ease:
            if at == 1:
                raise ValueError("The end boundary has no outgoing segment.")
            left, right = points[i:i+2]
            left["hold"] = key.ease == "hold"
            left["outgoing"] = {"value": left["value"]} if key.ease in ("smooth", "ease_in") else None
            right["incoming"] = {"value": right["value"]} if key.ease in ("smooth", "ease_out") else None
    return {"keys": points}


def revision(plan: Animation) -> str:
    """Return the content digest that names one version of an animation."""
    fields = plan.model_dump(mode="json", exclude={"cut"} if plan.cut is None else set())
    data = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def revise(plan: Animation, changes: list[Change]) -> Animation:
    """Apply a batch atomically. A null parameter restores its catalog default."""
    effects = list(plan.effects)
    for change in changes:
        pos = next((i for i, e in enumerate(effects) if e.id == change.id), None)
        if change.op == "add":
            if pos is not None:
                raise ValueError(f"Duplicate effect {change.id}.")
            effect = Effect.model_validate({"id": change.id, **change.fields})
        else:
            if pos is None:
                raise ValueError(f"Missing effect {change.id}.")
            effect = effects.pop(pos)
            if change.op == "remove":
                continue
            if change.key:
                effects.insert(pos, _edit_key(effect, change.key, plan.frames, change.op == "unkey"))
                continue
            if change.op == "update":
                patch = dict(change.fields)
                params = patch.pop("params", {})
                if not isinstance(params, dict):
                    raise ValueError("params must be an object.")
                merged = {**effect.params, **params}
                data = {**effect.model_dump(), **patch, "params": {k: v for k, v in merged.items() if v is not None}}
                effects.insert(pos, Effect.model_validate(data))
                continue
        dest = len(effects) if change.index is None else change.index
        if dest > len(effects):
            raise ValueError("Index outside the effect stack.")
        effects.insert(dest, effect)
    return Animation.model_validate({**plan.model_dump(), "effects": effects})
