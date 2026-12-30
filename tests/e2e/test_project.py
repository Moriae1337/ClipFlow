"""Matched project renders with deterministic picture and audio clocks."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipflow.core.contracts.project import Adjustment, ProjectPlan, ReviewPolicy
from clipflow.core.workspace import Workspace
from clipflow.editing.project import project_render
from clipflow.editing.project.project_render import render_project

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")


def _test_video(tmp_path, seconds):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=24:d={seconds}", "-f", "lavfi",
         "-i", "sine=f=440:d=8", str(tmp_path / "test.mp4")],
        check=True,
    )


def _luma(path):
    import av

    with av.open(str(path)) as media:
        return np.array([f.to_ndarray(format="gray").mean() for f in media.decode(video=0)])


def test_project(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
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
    assert "layers" not in snapshot and snapshot["audio_lock"] is None
    with pytest.raises(ValueError, match="version"):
        ProjectPlan.model_validate(dict(snapshot, version=1))
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        ProjectPlan(**snapshot, typography=None, subtitles=None)
    restored = ProjectPlan.model_validate(snapshot)
    assert restored.model_dump_json() == plan.model_dump_json()
    assert "layers" not in ProjectPlan.model_json_schema()["properties"]
    with pytest.raises(ValueError, match="extra_forbidden"):
        ProjectPlan.model_validate(dict(snapshot, layers=[]))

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
    np.testing.assert_array_equal(_luma(tmp_path / full["output"]), reference)
    last = render_project(ws, full["plan"], True, start=23, end=24)
    assert full["editable_audio"]["version"] == last["editable_audio"]["version"]
    assert full["editable_audio"]["state"] == "rendered"
    assert full["editable_audio"]["path"] == full["mix"]["plan"]
    assert full["sound"] == "AudioTimeline" and "replaced_audio" not in full
    assert full["mix"]["audio_lock"]["master_sha256"] == last["mix"]["audio_lock"]["master_sha256"]
    np.testing.assert_allclose(_luma(tmp_path / last["output"]), reference[23:24], atol=5)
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
    for _ in range(3):
        for reuse in (False, True):
            data, frames = run(reuse=reuse)
            assert all(b["cached"] == reuse for b in data["blocks"])
            output = tmp_path / data["output"]
            assert list(output.parent.glob("*.mp4")) == [output]
            assert not list(output.parent.glob("*.pts"))
            assert not list((tmp_path / "output/.clipflow-tmp").iterdir())
            np.testing.assert_array_equal(frames, reference)
    _, excerpt = run(start=8, end=17)
    np.testing.assert_allclose(excerpt, reference[8:17], atol=5)
    plan.animation = [dict(id="pulse", kind="flash", start=6, end=7)]
    animated, pixels = run()
    assert abs(pixels[6] - reference[6]) > 50
    assert np.flatnonzero(abs(pixels - reference) > 5).tolist() == [6]
    animation = json.loads((tmp_path / animated["animation"]["path"]).read_bytes())
    assert animation["effects"][0]["start"] == 6
    assert (tmp_path / animation["video"]).is_file()
    with av.open(str(tmp_path / animated["output"])) as media, av.open(str(tmp_path / result["output"])) as original:
        audio = np.concatenate([frame.to_ndarray() for frame in media.decode(audio=0)], axis=-1)
        expected = np.concatenate([frame.to_ndarray() for frame in original.decode(audio=0)], axis=-1)
        assert np.any(audio)
        np.testing.assert_array_equal(audio, expected)
    assert not (tmp_path / animated["output"]).with_name("animation.mp4").exists()
    plan.animation = []
    plan.adjustments = [Adjustment(start=6, end=10, brightness=0.15)]
    _, graded = run()
    assert np.flatnonzero(abs(graded - reference) > 5).tolist() == [6, 7, 8, 9]
    plan.edit.clips[0].source_start += 0.125
    plan.edit.clips[0].source_end += 0.125
    changed, _ = run()
    assert [b["cached"] for b in changed["blocks"]] == [False, True]
    short, _ = run(start=13, end=18)
    assert len(short["blocks"]) == 1
    with pytest.raises(ValueError):
        render_project(ws, plan, True, 10, 5)


def test_linked_picture_renders_when_the_song_range_starts_late(tmp_path, monkeypatch):
    pytest.importorskip("av")
    _test_video(tmp_path, 3)
    clips = [
        dict(asset_path="test.mp4", source_start=1 + i, source_end=1.5 + i,
             timeline_start=6 + i / 2, timeline_end=6.5 + i / 2)
        for i in range(2)
    ]
    # The song range starts after the one-second edit would have run out of silence.
    edit = dict(music_path="test.mp4", music_start=6, music_end=7, clips=clips, transition_fps=24,
                transitions=[dict(after_clip=0, duration_frames=4)])
    ws, plan = Workspace(tmp_path), ProjectPlan(width=160, height=90, edit=edit)
    result = render_project(ws, plan, render=True)
    assert result["linked_picture"] and result["qa"]["frames"] == 24

    run = project_render._run

    def interrupt_mux(folder, args):
        output = folder / Path(args[-1])
        if output.name == "preview.mp4":
            output.write_bytes(b"partial")
            raise OSError("disk full")
        return run(folder, args)

    monkeypatch.setattr(project_render, "_run", interrupt_mux)
    with pytest.raises(OSError, match="disk full"):
        render_project(ws, plan, render=True, reuse=False)
    assert not list((tmp_path / "output/.clipflow-tmp").iterdir())
    assert list((tmp_path / "output/mcp").glob("project-*/*.mp4")) == [tmp_path / result["output"]]


def test_only_joined_shots_render_together_and_finished_shots_are_encoded_once(tmp_path):
    av = pytest.importorskip("av")
    _test_video(tmp_path, 5)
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

    # Agents delete old project folders to free the disk. The finished shots must outlive them.
    for folder in (tmp_path / "output/mcp").glob("project-*"):
        assert not [path for path in folder.glob("*.mp4") if path.name != "preview.mp4"]
        shutil.rmtree(folder)
    again = render_project(ws, plan, render=True)
    assert all(b["cached"] for b in again["blocks"]) and again["qa"]["clock_ok"]

    shots = sorted(ws.cache_path("picture").glob("*.json"))
    os.utime(shots[0], (1, 1))
    project_render._trim_pictures(ws, limit=1)
    left = sorted(ws.cache_path("picture").glob("*.json"))
    assert left == shots[1:] and not shots[0].with_suffix(".mp4").exists()
