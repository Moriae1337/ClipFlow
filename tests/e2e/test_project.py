"""Matched project renders with deterministic picture and audio clocks."""

import json
import shutil
import subprocess
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from clipflow.core.contracts.project import Adjustment, ProjectPlan, ReviewPolicy
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_render import render_project, replace_project_source


def _luma(path):
    import av

    with av.open(str(path)) as media:
        return np.array([f.to_ndarray(format="gray").mean() for f in media.decode(video=0)])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_project(tmp_path, monkeypatch):
    pytest.importorskip("av")
    ws = Workspace(tmp_path)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=160x90:r=24:d=2,geq=lum='if(lt(N,24),30+7*N,16)':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=2",
            "-crf",
            "0",
            str(tmp_path / "test.mp4"),
        ],
        check=True,
    )
    plan = ProjectPlan(
        width=160,
        height=90,
        edit=dict(
            music_path="test.mp4",
            music_start=0.25,
            music_end=1.25,
            clips=[
                dict(
                    asset_path="test.mp4",
                    source_start=t,
                    source_end=t + 0.5,
                    timeline_start=0.25 + i / 2,
                    timeline_end=0.75 + i / 2,
                )
                for i, t in enumerate([0.125, 1])
            ],
        ),
    )
    assert render_project(ws, plan)["total"] == 24
    snapshot = plan.model_dump(mode="json")
    assert snapshot["version"] == 2
    assert snapshot["layers"] == [] and snapshot["audio_lock"] is None
    with pytest.raises(ValueError, match="version"):
        ProjectPlan.model_validate(dict(snapshot, version=1))
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ProjectPlan(**snapshot, typography=None, subtitles=None)
    assert ProjectPlan.model_validate(snapshot).model_dump_json() == plan.model_dump_json()
    title = dict(id="title", source_id="title.png", start_frame=23, duration_frames=1)
    layered = ProjectPlan.model_validate(dict(snapshot, layers=[title]))
    restored = ProjectPlan.model_validate_json(layered.model_dump_json())
    assert restored == layered
    for change, message in (({"duration_frames": 2}, "extends beyond"), ({"id": "base"}, "Duplicate layer")):
        with pytest.raises(ValueError, match=message):
            render_project(ws, ProjectPlan.model_validate(dict(snapshot, layers=[{**title, **change}])))
    with pytest.raises(FileNotFoundError, match="title.png"):
        render_project(ws, restored, render=True)
    from PIL import Image

    Image.new("RGBA", (160, 90), "white").save(tmp_path / "title.png")
    info = render_project(ws, restored, start=23, end=24)["layers"]
    assert info["order"] == ["base", "title"] and info["render_supported"]
    with pytest.raises(ValueError, match="no visual layers"):
        replace_project_source(ws, plan, "title", "title.png")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        replace_project_source(ws, restored, "title", "missing.png")
    assert not (tmp_path / "output").exists()

    Image.new("RGBA", (160, 90), (0, 255, 0, 128)).save(tmp_path / "title_v2.png")
    original = restored.model_dump(mode="json")
    revised = replace_project_source(ws, restored, "title", "title_v2.png")
    revision_path = tmp_path / revised["plan"]
    revision_bytes = revision_path.read_bytes()
    saved = ProjectPlan.model_validate_json(revision_bytes)
    expected = restored.model_dump(mode="json")
    expected["layers"][0]["source_id"] = "title_v2.png"
    assert saved.model_dump(mode="json") == expected
    assert restored.model_dump(mode="json") == original
    assert render_project(ws, revised["plan"])["layers"] == info

    with pytest.raises(ValueError, match="lose transparency"):
        replace_project_source(ws, revised["plan"], "title", "title.png")
    reverted = replace_project_source(ws, revised["plan"], "title", "title.png", allow_alpha_loss=True)
    assert reverted["revision"] != revised["revision"]
    assert ProjectPlan.model_validate_json((tmp_path / reverted["plan"]).read_bytes()) == restored
    assert revision_path.read_bytes() == revision_bytes
    assert not list((tmp_path / "output").rglob("*.mp4"))

    def run(**kwargs):
        result = render_project(ws, plan, True, **kwargs)
        assert result["qa"]["clock_ok"], result["qa"]
        return result, _luma(tmp_path / result["output"])

    result, reference = run()
    profile = tmp_path / "profile.jsonl"
    monkeypatch.setenv("CLIPFLOW_PROFILE", str(profile))
    full = render_project(ws, restored, True)
    monkeypatch.delenv("CLIPFLOW_PROFILE")
    assert all(block["cached"] for block in full["blocks"])
    rows = [json.loads(line) for line in profile.read_text(encoding="utf-8").splitlines()]
    stages = {row["operation"] for row in rows}
    assert {"project.prepare", "project.piece", "project.finish", "project.qa"} <= stages
    assert [row["cached"] for row in rows if row["operation"] == "project.piece"] == [True] * len(full["blocks"])
    assert any(stage.startswith("process.") for stage in stages)
    saved = json.loads((tmp_path / full["output"]).with_name("report.json").read_text(encoding="utf-8"))
    assert saved["stage_seconds"].keys() == {"prepare", "pieces", "finish", "qa"}
    assert all(block["seconds"] >= 0 for block in saved["blocks"])
    assert np.flatnonzero(_luma(tmp_path / full["output"]) > 240).tolist() == [23]
    last = render_project(ws, full["plan"], True, start=23, end=24)
    assert full["editable_audio"]["version"] == last["editable_audio"]["version"]
    assert full["editable_audio"]["state"] == "rendered"
    assert full["editable_audio"]["path"] == full["mix"]["plan"]
    assert full["sound"] == "AudioTimeline" and "replaced_audio" not in full
    assert full["mix"]["audio_lock"]["master_sha256"] == last["mix"]["audio_lock"]["master_sha256"]
    assert (_luma(tmp_path / last["output"]) > 240).tolist() == [True]
    print(result["qa"])
    assert "qa_policy" not in result
    policy = ReviewPolicy(still_seconds=0.75)
    revised, pixels = run(qa_policy=policy)
    assert revised["qa_policy"] == policy.model_dump()
    assert revised["qa"]["intervals"] == [dict(kind="black", start=12, end=24)]
    assert all(block["cached"] for block in revised["blocks"])
    np.testing.assert_array_equal(reference, pixels)
    with pytest.raises(ValueError):
        ReviewPolicy(still_seconds=-1)
    with pytest.raises(ValueError):
        ReviewPolicy.model_validate({"still_second": 1})

    assert ProjectPlan.model_validate_json((tmp_path / result["plan"]).read_bytes()) == plan
    assert render_project(ws, result["plan"]) == render_project(ws, plan)
    with pytest.raises(ValueError, match="inside"):
        render_project(ws, "../escaped.json")
    future = plan.model_dump(mode="json")
    future["edit"]["clips"][0]["unknown_stack"] = []
    with pytest.raises(ValueError, match="unknown_stack"):
        ProjectPlan.model_validate(future)
    assert result["qa"]["anchors"][0]["source_pts"] == pytest.approx(0.125)
    assert result["qa"]["anchors"][1]["status"] == "ambiguous"
    assert {x["kind"]: x["start"] for x in result["qa"]["intervals"]} == {"black": 12, "still": 12}
    times = {True: [], False: []}
    for _ in range(3):
        for reuse in (False, True):
            begin = perf_counter()
            data, frames = run(reuse=reuse)
            times[reuse].append(perf_counter() - begin)
            assert all(b["cached"] == reuse for b in data["blocks"])
            np.testing.assert_array_equal(frames, reference)
    print(times, {k: median(v) for k, v in times.items()})
    _, excerpt = run(start=8, end=17)
    print("range max", max(abs(excerpt - reference[8:17])))
    np.testing.assert_allclose(excerpt, reference[8:17], atol=5)
    plan.animation = [dict(id="pulse", kind="invert", start=6, end=7)]
    animated, pixels = run()
    print("invert", pixels - reference)
    assert abs(pixels[6] - reference[6]) > 50
    assert np.flatnonzero(abs(pixels - reference) > 5).tolist() == [6]
    from clipflow.picture.animation.snapshots import load_animation

    assert load_animation(ws, animated["animation"]["path"]).effects[0].start == 6
    plan.animation = []
    plan.adjustments = [Adjustment(start=6, end=10, brightness=0.15)]
    _, graded = run()
    print("grade delta", graded - reference)
    assert np.flatnonzero(abs(graded - reference) > 5).tolist() == [6, 7, 8, 9]
    plan.edit.clips[0].source_start += 0.125
    plan.edit.clips[0].source_end += 0.125
    changed, _ = run()
    assert [b["cached"] for b in changed["blocks"]] == [False, True]
    short, _ = run(start=13, end=18)
    assert len(short["blocks"]) == 1
    with pytest.raises(ValueError):
        render_project(ws, plan, True, 10, 5)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_linked_picture_renders_when_the_song_range_starts_late(tmp_path):
    pytest.importorskip("av")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=3", "-f", "lavfi",
         "-i", "sine=f=440:d=8", str(tmp_path / "test.mp4")],
        check=True,
    )
    clips = [
        dict(asset_path="test.mp4", source_start=1 + i, source_end=1.5 + i,
             timeline_start=6 + i / 2, timeline_end=6.5 + i / 2)
        for i in range(2)
    ]
    # The song range starts after the one-second edit would have run out of silence.
    edit = dict(music_path="test.mp4", music_start=6, music_end=7, clips=clips, transition_fps=24,
                transitions=[dict(after_clip=0, duration_frames=4)])
    result = render_project(Workspace(tmp_path), ProjectPlan(width=160, height=90, edit=edit), render=True)
    assert result["linked_picture"] and result["qa"]["frames"] == 24


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_only_joined_shots_render_together_and_finished_shots_are_encoded_once(tmp_path):
    av = pytest.importorskip("av")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=5", "-f", "lavfi",
         "-i", "sine=f=440:d=8", str(tmp_path / "test.mp4")],
        check=True,
    )
    clips = [
        dict(asset_path="test.mp4", source_start=0.5 + i, source_end=1 + i, timeline_start=i / 2, timeline_end=i / 2 + 0.5,
             effect_stack=dict(effects=[dict(kind="transform", scale=1.1)]) if i == 3 else None)
        for i in range(4)
    ]
    edit = dict(music_path="test.mp4", music_start=0, music_end=2.25, clips=clips, transition_fps=24,
                transitions=[dict(after_clip=1, duration_frames=4, post=dict(effects=[dict(kind="flash", mix=0.5)]))])
    ws, plan = Workspace(tmp_path), ProjectPlan(width=160, height=90, edit=edit)
    result = render_project(ws, plan, render=True)
    assert [(b["frame"], b["clip"], b.get("clips")) for b in result["blocks"]] == [
        (0, 0, None), (12, None, [1, 2]), (36, 3, None), (48, None, None)]
    assert result["picture_encodes"] == 1 and result["qa"]["clock_ok"] and result["qa"]["frames"] == 54
    with av.open(str(tmp_path / result["output"])) as media:
        shown = [frame.pts * frame.time_base for frame in media.decode(video=0)]
    assert [round(at * 24, 3) for at in shown] == list(range(54))
    joined = _luma(tmp_path / result["output"])

    # A grade needs a second encode, yet it reuses every shot and keeps the same frames in place.
    graded = render_project(ws, plan.model_copy(update=dict(adjustments=[Adjustment(brightness=0)])), render=True)
    assert graded["picture_encodes"] == 2 and all(b["cached"] for b in graded["blocks"])
    assert abs(_luma(tmp_path / graded["output"]) - joined).max() < 1.5

    plan.edit.clips[0].source_start += 0.125
    plan.edit.clips[0].source_end += 0.125
    changed = render_project(ws, plan, render=True)
    assert [b["cached"] for b in changed["blocks"]] == [False, True, True, True]
