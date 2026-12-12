"""Apply validated, non-destructive changes to an ordered animation."""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import Field, StrictInt, model_validator

from clipflow.animation.model import Animation, Effect, Record


class Change(Record):
    """Edit an effect by stable ID. A parameter curve is replaced as one value."""

    op: Literal["add", "update", "remove", "move"]
    id: str
    fields: dict = Field(default_factory=dict)
    index: Optional[StrictInt] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_fields(self) -> Change:
        if "id" in self.fields or (self.op == "update" and "kind" in self.fields):
            raise ValueError("ID and kind cannot change in place.")
        if self.op in ("add", "update") and not self.fields:
            raise ValueError("Supply fields to add or update.")
        if self.op in ("move", "remove") and self.fields:
            raise ValueError("Move and remove take no fields.")
        if self.op == "move" and self.index is None:
            raise ValueError("Move needs a destination index.")
        if self.index is not None and self.op not in ("move", "add"):
            raise ValueError("Only move or add accepts an index.")
        return self


def revision(plan: Animation) -> str:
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
