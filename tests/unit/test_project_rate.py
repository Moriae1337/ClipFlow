import inspect
import typing

import pytest
from pydantic import BaseModel

from clipflow.core.contracts.project import ProjectPlan
from clipflow.editing.project.project_revision import change_rate


def plan(fps=24, **fields):
    clips = [dict(asset_path=f"{i}.mp4", source_start=0, source_end=2, timeline_start=i * 2, timeline_end=i * 2 + 2,
                  framing=dict(x=0.3, zoom=1.5))
             for i in range(3)]
    edit = dict(clips=clips, music_path="song.wav", music_start=0, music_end=6, **fields.pop("edit", {}))
    return ProjectPlan.model_validate(dict(edit=edit, fps=fps, **fields))


@pytest.mark.parametrize("fps", [60, 45, 30, 12])
def test_effects_and_markers_keep_their_moments(fps):
    old = plan(adjustments=[dict(start=12, end=13, brightness=0.5), dict(start=13, end=40), dict(start=100)],
               markers=[dict(frame=17, label="hit"), dict(frame=143, label="last")],
               edit=dict(transition_fps=24, transitions=[
                   dict(after_clip=0, duration_frames=12, outgoing=dict(effects=[dict(kind="blur", sigma=0.01)])),
                   dict(after_clip=1, duration_frames=10, mode="over", left_tail=5, right_head=5)]))
    new = change_rate(old, fps)
    half = 0.5 / fps + 1e-9
    for before, after in zip(old.adjustments, new.adjustments):
        assert abs(before.start / 24 - after.start / fps) <= half
        assert after.end is before.end is None or after.end > after.start
    assert new.adjustments[0].end == new.adjustments[1].start or fps == 12  # Neighbours leave no gap.
    assert abs(new.markers[0].frame / fps - 17 / 24) <= half and new.markers[1].frame < 6 * fps
    for before, after in zip(old.edit.transition_windows(), new.edit.transition_windows()):
        assert abs(before.cut / 24 - after.cut / fps) <= half
        assert abs((before.end - before.start) / 24 - (after.end - after.start) / fps) <= 2.5 / fps
    assert new.fps == new.edit.transition_fps == fps and new.edit.clips == old.edit.clips
    assert old.fps == 24 and change_rate(old, 24) is old


@pytest.mark.parametrize("fields, reason", [
    (dict(layers=[dict(id="title", source_id="title.mov", duration_frames=5)]), "one frame rate"),
    (dict(edit=dict(transition_fps=24, transitions=[
        dict(after_clip=0, duration_frames=6, mode="over", left_tail=3, right_head=3,
             track_matte=dict(asset_path="matte.mp4", mode="luma"))])), "one frame per output frame"),
])
def test_parts_that_follow_their_media_frame_by_frame_are_left_to_the_agent(fields, reason):
    with pytest.raises(ValueError, match=reason):
        change_rate(plan(**fields), 60)


def test_every_field_counted_in_frames_is_known():
    """A new frame-counted field must be handled in `change_rate` before it is added here."""
    found = set()
    seen = set()

    def visit(kind):
        for part in typing.get_args(kind):
            visit(part)
        if inspect.isclass(kind) and issubclass(kind, BaseModel) and kind not in seen:
            seen.add(kind)
            for name, field in kind.model_fields.items():
                if kind is ProjectPlan and name in ("layers", "audio", "audio_lock"):
                    continue  # Layers are refused; sound is timed in seconds.
                if any(word in f"{name} {field.description or ''}".lower() for word in ("frame", "fps", "tail", "head")):
                    found.add((kind.__name__, name))
                visit(field.annotation)
        elif isinstance(kind, typing.TypeVar):
            visit(kind.__bound__)

    visit(ProjectPlan)
    found.discard(("TimelineClip", "framing"))  # Spatial crop, unchanged by a rate conversion.
    assert found == {
        ("ProjectPlan", "fps"), ("ProjectPlan", "animation"), ("Marker", "frame"), ("EditPlan", "transition_fps"),
        ("PlanTransition", "duration_frames"), ("PlanTransition", "left_tail"), ("PlanTransition", "right_head"),
        ("ParameterLink", "offset_frames"), ("DisplacementEffect", "start_frame"), ("TrackMatte", "start_frame"),
    }
