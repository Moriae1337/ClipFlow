"""Bind effects to existing cut playback intervals without modifying the montage."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

from pydantic import Field, StrictInt, model_validator

from clipflow.core.contracts.animation import Animation, CutReference, Effect, Rate, Record, Shot
from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.workspace import Workspace


class Placement(Record):
    """Apply a list of local effects to selected shots, or to the whole output."""

    clips: tuple[StrictInt, ...] = ()
    effects: tuple[Effect, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def unique_clips(self):
        if len(set(self.clips)) != len(self.clips) or any(i < 0 for i in self.clips):
            raise ValueError("Use unique nonnegative clip indices.")
        return self


def cut_reference(workspace: Workspace, path: str, fps: int) -> tuple[CutReference, int]:
    """Quantize both shot boundaries on the existing song clock."""
    source = workspace.document(path, ".json", 16)
    raw = source.read_bytes()
    edit = EditPlan.model_validate_json(raw)
    if not edit.clips or type(fps) is not int or not 1 <= fps <= 240:
        raise ValueError("Expected video clips and a positive integer preview rate up to 240.")
    if getattr(edit, "transition_fps", None) not in (None, fps):
        raise ValueError("Output rate must match the transition clock.")
    total = preview_frame(edit.music_end, edit.music_start, fps)
    shots = tuple(Shot(index=i, start=preview_frame(c.timeline_start, edit.music_start, fps),
                       end=preview_frame(c.timeline_end, edit.music_start, fps)) for i, c in enumerate(edit.clips))
    cursor = 0
    for shot in sorted(shots, key=lambda x: x.start):
        if not cursor <= shot.start < shot.end <= total:
            raise ValueError("Overlapping, empty or out-of-range shots.")
        cursor = shot.end
    return CutReference(plan=source.relative_to(workspace.root).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                        music_start=edit.music_start, shots=shots), total


def place(cut: CutReference, placements: list[Placement]) -> tuple[Effect, ...]:
    """Keep normalized curves intact while translating each local effect window."""
    result: list[Effect] = []
    for item in placements:
        if not item.clips:
            result.extend(item.effects)
            continue
        for i in item.clips:
            if i >= len(cut.shots):
                raise ValueError(f"Clip {i} is outside the cut.")
            shot = cut.shots[i]
            for e in item.effects:
                start = shot.start + e.start
                end = shot.start + e.end if e.end is not None else shot.end
                if not shot.start <= start < end <= shot.end:
                    raise ValueError(f"{e.id}: effect exceeds clip {i}.")
                result.append(Effect.model_validate({**e.model_dump(), "id": f"c{i}_{e.id}", "start": start,
                                                     "end": end}))
                if len(result) > 64:
                    raise ValueError("Use up to 64 effects per animation.")
    return tuple(result)


def verify_cut(workspace: Workspace, plan: Animation) -> None:
    """Check that the edit plan still matches the cut an animation was bound to.

    Raises:
        ValueError: If the plan or its frame count changed.
    """
    if plan.cut is not None:
        ref, total = cut_reference(workspace, plan.cut.plan, plan.rate.numerator)
        if plan.cut != ref or total != plan.frames:
            raise ValueError("EditPlan changed or binding does not match. Rebind the cut.")


def bind_cut(workspace: Workspace, video: str, edit_plan: str, placements: list[Placement], fps: int) -> Animation:
    """Bind a supplied matching preview as the visual and audio base of a new recipe."""
    from clipflow.picture.rendering.animation_video import probe_stream

    source: Path = workspace.video(video, allow_generated=True)
    ref, total = cut_reference(workspace, edit_plan, fps)
    info = probe_stream(source)
    if Fraction(info.get("avg_frame_rate", "0")) != fps or int(info.get("nb_frames", -1)) != total:
        raise ValueError(f"Expected a matching {total}-frame preview at {fps} fps.")
    return Animation(video=video, frames=total, rate=Rate(numerator=fps), cut=ref, effects=place(ref, placements))
