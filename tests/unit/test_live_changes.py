import json
import os
import time

from clipflow.application import live_changes
from clipflow.application.live_changes import changes, read_plan, version_changes
from clipflow.application.live_media import publish


def _clip(asset, source_start, start, end, **extra):
    return dict(asset_path=asset, source_start=source_start, source_end=source_start + end - start,
                timeline_start=start, timeline_end=end, speed=1.0, **extra)


def _plan(clips, **extra):
    edit = dict(music_path="bed.wav", music_start=10.0, music_end=16.0, clips=clips)
    edit.update(extra.pop("edit", {}))
    return dict(version=1, fps=24, width=1280, height=720, edit=edit, **extra)


BASE = [_clip("a.mp4", 1, 10, 12), _clip("b.mp4", 5, 12, 14), _clip("c.mp4", 0, 14, 16)]


def test_identical_plans_have_no_changes():
    assert changes(_plan(BASE), _plan(json.loads(json.dumps(BASE)))) == []


def test_shot_changes_are_named_on_the_new_output_clock():
    clips = [dict(BASE[0], source_start=1.5, source_end=3.5),  # trimmed
             _clip("d.mp4", 7, 12, 14),  # replaces b.mp4 in the same place
             dict(BASE[2], effect_stack=dict(effects=[dict(kind="glow")]))]
    found = {(c["area"], c["action"]): c for c in changes(_plan(BASE), _plan(clips))}
    assert found["shot", "trimmed"]["start"] == 0 and found["shot", "trimmed"]["end"] == 2
    assert found["shot", "replaced"]["text"] == "shot b.mp4 5.00s -> d.mp4 7.00s"
    assert (found["shot", "replaced"]["start"], found["shot", "replaced"]["end"]) == (2, 4)
    assert found["effect", "changed"]["text"] == "effects added glow"
    assert ("shot", "removed") not in found  # Said once, by the replacement.


def test_speed_transition_title_grade_and_layer_changes():
    fast = dict(BASE[1], speed=2.0, source_end=BASE[1]["source_start"] + 4)
    old = _plan(BASE)
    new = _plan([BASE[0], fast, BASE[2]],
                edit=dict(transitions=[dict(after_clip=0, duration_frames=12, incoming=dict(effects=[dict(kind="zoom")]))]),
                typography=dict(titles=[dict(text="Hello", start=24, end=72)]),
                adjustments=[dict(start=0, end=24, contrast=1.2)],
                layers=[dict(id="logo", source_id="logo.png", start_frame=96, duration_frames=24)], lut="warm.cube")
    found = {c["area"]: c for c in changes(old, new)}
    assert found["speed"]["text"] == "speed 1x -> 2x"
    assert found["transition"]["text"] == "transition zoom" and found["transition"]["start"] == 1.75
    assert (found["title"]["start"], found["title"]["end"]) == (1, 3)
    assert found["grade"]["end"] == 1 and found["layer"]["start"] == 4
    assert found["layer"]["text"] == "layer logo (logo.png) added"
    assert found["look"]["text"] == "LUT changed" and found["look"]["end"] == 6


def test_transitions_follow_their_cut_when_a_shot_is_inserted_before_it():
    move = dict(after_clip=1, duration_frames=6, mode="over")
    old = _plan(BASE, edit=dict(transitions=[move]))
    clips = [_clip("a.mp4", 1, 10, 11), _clip("e.mp4", 0, 11, 12), BASE[1], BASE[2]]
    new = _plan(clips, edit=dict(transitions=[dict(move, after_clip=2)]))
    assert not [c for c in changes(old, new) if c["area"] == "transition"]


def _project(root, plan, frames=48):
    root.mkdir(parents=True, exist_ok=True)
    (root / "project.json").write_text(json.dumps(plan))
    (root / "report.json").write_text(json.dumps(dict(output="preview.mp4", start=0, end=frames, total=frames)))


def test_published_versions_keep_their_own_plan(tmp_path, monkeypatch):
    monkeypatch.setattr("clipflow.application.live_media._complete", lambda *args: True)
    root, folder = tmp_path / "project", tmp_path / "output/live"
    video = root / "preview.mp4"
    _project(root, _plan(BASE))
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"one")
    first = publish(video, folder)
    _project(root, _plan(BASE[:2]))
    video.write_bytes(b"second")
    time.sleep(0.01)
    os.utime(video)
    second = publish(video, folder)
    assert read_plan(first)["edit"]["clips"] == BASE
    assert version_changes([first, second], 1)[0]["text"] == "shot removed: c.mp4 0.00s"
    assert version_changes([first, second], 0) is None
    (root / "report.json").write_text(json.dumps(dict(output="other.mp4", start=0, end=48, total=48)))
    assert live_changes.project_for(video) is None  # A report for another render is never trusted.
