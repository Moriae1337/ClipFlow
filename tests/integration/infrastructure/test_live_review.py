"""Exercise native Live navigation, immutable anchors and feedback across MCP turns."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import pytest

from clipflow.application import live_feedback as feedback
from clipflow.application.live_media import publish, session_files
from clipflow.application.mcp.edit_workflow import workflow
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.cli import main
from clipflow.interfaces.commands import live
from clipflow.interfaces.commands.live_review import FrameIndex, ReviewSession, open_video


@pytest.fixture
def movie(tmp_path):
    path = tmp_path / "one.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=2",
                    "-c:v", "libx264", "-bf", "3", str(path)], check=True)
    return path


def test_keyframe_decode_and_project_reopen(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    monkeypatch.setattr(live, "_desktop", lambda _: 0)
    monkeypatch.setattr(live.sys, "platform", "win32")
    assert main(["live", str(movie), "--project", str(tmp_path)]) == 0
    assert main(["live", "--project", str(tmp_path)]) == 0
    assert open_video(movie, folder) in session_files(folder).values()
    assert len(session_files(folder)) == 1
    clock = FrameIndex(movie)
    assert clock.metadata()["count"] == 48
    assert clock.times[24] == 1
    import av

    with av.open(str(movie)) as container:
        expected = [f.to_ndarray(format="bgr24") for f in container.decode(video=0)]
    for i in (47, 11, 10, 0):
        clock.image(i, tmp_path / "image.png")
        assert (cv2.imread(str(tmp_path / "image.png")) == expected[i]).all()


def test_feedback_roundtrip_survives_new_run_and_rejects_stale_reply(movie, tmp_path):
    folder = tmp_path / "output/live"
    snapshot = open_video(movie, folder)
    rev = next(iter(session_files(folder)))
    ui = ReviewSession(folder, tmp_path)
    ws = Workspace(tmp_path)
    comment = dict(action="add", revision=rev, frame=4, end=8, text="Tighten the reaction")
    with pytest.raises(ValueError):
        ui.execute(dict(comment, text=" "))
    saved, = ui.execute(comment)["notes"]
    assert saved["seconds"] == pytest.approx(4 / 24)
    run = "1" * 32
    state = workflow(ws, dict(op="start", baseline=snapshot.relative_to(tmp_path).as_posix(), run=run))
    assert state["feedback"]["items"][0]["text"] == comment["text"]
    request = dict(op="feedback", id=saved["id"], version=1, status="addressed", reply="Shortened the hold")
    workflow(ws, request)
    with pytest.raises(ValueError):
        workflow(ws, request)
    response, = ui.execute(dict(action="notes", revision=rev))["notes"]
    assert response["reply"] == request["reply"]
    with pytest.raises(ValueError):
        workflow(ws, dict(request, status="resolved", version=2))
    ui.execute(dict(action="decision", revision=rev, id=saved["id"], version=2, status="resolved"))
    assert workflow(ws, dict(op="feedback"))["feedback"]["total"] == 0
    feedback.update(folder, saved["id"], 3, "pending", user=True)
    assert workflow(ws, dict(op="status", run=run))["feedback"]["total"] == 1
    second = tmp_path / "two.mp4"
    second.write_bytes(movie.read_bytes())
    open_video(second, folder)
    assert workflow(ws, dict(op="feedback"))["feedback"]["total"] == 0
    assert open_video(movie, folder) == snapshot
    assert workflow(ws, dict(op="feedback"))["feedback"]["items"][0]["id"] == saved["id"]


def test_variable_rate_frame_clock_uses_presentation_times(movie, tmp_path):
    output = tmp_path / "variable.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(movie), "-vf",
                    "select='lt(n,24)+not(mod(n,2))'", "-fps_mode", "vfr", str(output)], check=True)
    clock = FrameIndex(output)
    assert clock.metadata()["times"][25] == pytest.approx(26 / 24)
    assert len(clock.pts) == 36
    clock.image(25, tmp_path / "vfr.png")


def test_nested_live_project_and_non_mp4_input(movie, tmp_path):
    root = tmp_path / "older"
    container = tmp_path / "older.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(movie), "-c", "copy", str(container)], check=True)
    folder = root / "output/live"
    snapshot = open_video(container, folder)
    assert FrameIndex(snapshot).metadata()["count"] == 48
    revision = next(iter(session_files(folder)))
    feedback.add(folder, revision, "Keep this", 0, 0, 0, 0, {})
    ws = Workspace(tmp_path)
    page = workflow(ws, dict(op="feedback", live_project="older"))["feedback"]
    assert page["initial"] == page["latest"] == snapshot.relative_to(tmp_path).as_posix()
    state = workflow(ws, dict(op="start", run="2"*32, baseline=page["initial"], live_project="older"))
    assert state["feedback"]["items"][0]["video"] == page["initial"]
    with pytest.raises(ValueError):
        workflow(ws, dict(op="feedback", live_project=".."))


def test_recut_suggestion_requires_one_matching_continuous_range(movie, tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    video = root / "preview.mp4"
    video.write_bytes(movie.read_bytes())
    clip = dict(source_start=2, source_end=3, timeline_start=0, timeline_end=1, speed=1)
    clips = [dict(clip, asset_path="a.mp4"), dict(clip, asset_path="b.mp4", timeline_start=1, timeline_end=2)]
    project = dict(fps=24, edit=dict(music_path="bed.wav", music_end=2, clips=clips))
    (root / "project.json").write_text(json.dumps(project))
    (root / "report.json").write_text(json.dumps(dict(output="preview.mp4", start=0, end=48, total=48)))
    folder = tmp_path / "output/live"
    info = feedback.read_navigation(publish(video, folder))
    assert info["cuts"] == [24]
    assert feedback.anchor(info, 23, 24) is None
    mark = feedback.anchor(info, 1, 6)
    assert mark["source"] == "a.mp4"
    moved = dict(info["segments"][0], first=24, stop=48)
    assert feedback.locate(dict(segments=[moved]), mark) == dict(frame=25, end_frame=30)
    assert feedback.locate(dict(segments=[moved, moved]), mark) is None
    assert feedback.locate(dict(segments=[]), mark) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Native WPF player")
def test_native_review_window(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    open_video(movie, folder)
    publish(movie, folder)
    publish(movie, tmp_path / "output/second/output/live")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    harness = Path(__file__).with_name("live_review_window.ps1")
    result = tmp_path / "result.txt"
    original = subprocess.Popen

    def launch(command, **kwargs):
        if isinstance(command, list) and "-STA" in command:
            command = [*command[:5], str(harness), *command[6:], command[5], str(result)]
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    assert live._desktop(folder) == 0
    assert result.read_text() == "passed"
    note, = feedback.notes(folder)
    assert note["frame"] == 9 and note["end_frame"] == 16 and note["text"] == "Frame \u0457"
    saved = json.loads((tmp_path / "settings.json").read_text())
    assert saved == {"CLIPFLOW_CACHE_DIR": str(tmp_path / "cache")}


def test_feedback_pages_keep_creation_order_after_replies(movie, tmp_path):
    folder = tmp_path / "output/live"
    open_video(movie, folder)
    revision = next(iter(session_files(folder)))
    keys = [feedback.add(folder, revision, f"Note {i}", i, i, i / 24, i / 24, {}) for i in range(10)]
    ws = Workspace(tmp_path)
    first = workflow(ws, dict(op="feedback"))["feedback"]
    assert first["next_offset"] == 8
    workflow(ws, dict(op="feedback", id=keys[0], version=1, status="in_progress", reply="Looking"))
    second = workflow(ws, dict(op="feedback", offset=8))["feedback"]
    assert [n["id"] for n in first["items"] + second["items"]] == keys


def test_slow_import_does_not_block_review_answers(movie, tmp_path, monkeypatch):
    import threading

    from clipflow.interfaces.commands import live_review

    folder = tmp_path / "output/live"
    open_video(movie, folder)
    revision = next(iter(session_files(folder)))
    release = threading.Event()

    def slow(path, target):
        release.wait(10)
        raise ValueError("cancelled")

    monkeypatch.setattr(live_review, "open_video", slow)
    ui = ReviewSession(folder, tmp_path)
    lines = [json.dumps(dict(seq=1, action="open", path="x.mkv")), "not json",
             json.dumps(dict(seq=2, action="notes", revision="missing")),
             json.dumps(dict(seq=3, action="notes", revision=revision))]
    ui.serve(lines)
    assert not (tmp_path / "1.json").exists()
    assert "no longer active" in json.loads((tmp_path / "2.json").read_text())["error"]
    assert json.loads((tmp_path / "3.json").read_text()) == {"notes": []}
    release.set()
    with ui.opening:
        assert json.loads((tmp_path / "1.json").read_text()) == {"error": "cancelled"}


def test_compact_mcp_feedback_roundtrip(movie, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from clipflow.interfaces.mcp.compact import create_compact_server

    folder = tmp_path / "output/live"
    open_video(movie, folder)
    revision = next(iter(session_files(folder)))
    key = feedback.add(folder, revision, "Hold the reaction longer", 3, 6, 0.125, 0.25, {})
    server = create_compact_server(SimpleNamespace(workspace=Workspace(tmp_path), inspect_frames=None))

    def call(**options):
        reply = asyncio.run(server.call_tool("review_edit", dict(action="workflow", options=options)))
        return json.loads(reply[0].text)

    note, = call(op="feedback")["feedback"]["items"]
    assert (note["id"], note["frame"], note["end_frame"]) == (key, 3, 6)
    call(op="feedback", id=key, version=1, status="needs_review", reply="Which beat should it land on?")
    saved, = feedback.notes(folder)
    assert (saved["status"], saved["version"]) == ("needs_review", 2)


def test_unreadable_feedback_store_does_not_break_workflow(movie, tmp_path):
    folder = tmp_path / "output/live"
    snapshot = open_video(movie, folder)
    (folder / feedback.DB).write_bytes(b"not a database" * 100)
    ws = Workspace(tmp_path)
    state = workflow(ws, dict(op="start", run="3" * 32, baseline=snapshot.relative_to(tmp_path).as_posix()))
    assert state["status"] == "active" and "feedback" not in state
    assert state["feedback_error"].startswith("Live comments unavailable")


def _preview_project(root, movie):
    project = root / "output/mcp/project-1"
    project.mkdir(parents=True)
    (project / "preview.mp4").write_bytes(movie.read_bytes())
    (project / "report.json").write_text("{}")


def test_project_scan_hides_scratch_and_seeds_previews(movie, tmp_path):
    from clipflow.application import live_projects

    publish(movie, tmp_path / "output/live")
    publish(movie, tmp_path / "output/pytest-01/output/live")
    _preview_project(tmp_path / "output/older", movie)
    (tmp_path / "output/empty").mkdir()
    rows = {r["name"]: r for r in live_projects.scan(tmp_path)}
    assert set(rows) == {"(workspace)", "pytest-01", "older"}
    assert rows["pytest-01"]["hidden"] and not rows["older"]["hidden"]
    assert (rows["older"]["kind"], rows["older"]["versions"]) == ("previews", 1)
    assert rows["(workspace)"]["kind"] == "live" and rows["(workspace)"]["open_notes"] == 0
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)
    (tmp_path / "tmp").mkdir()
    with pytest.raises(ValueError):
        ui.execute(dict(action="switch", path=str(tmp_path / "elsewhere/output/live")))
    result = ui.execute(dict(action="switch", path=rows["older"]["live"]))
    assert result["name"] == "older" and ui.folder == Path(rows["older"]["live"])
    assert len(session_files(ui.folder)) == 1


def test_sessions_are_archived_and_restored(movie, tmp_path, monkeypatch):
    from clipflow.application import live_projects

    monkeypatch.setattr(live, "_desktop", lambda folder: 0)
    folder = tmp_path / "output/live"
    assert main(["live", "--folder", str(folder), "--begin", "Agent cut"]) == 0
    agent = publish(movie, folder)
    second = tmp_path / "two.mp4"
    second.write_bytes(movie.read_bytes())
    imported = open_video(second, folder)
    assert list(session_files(folder).values()) == [imported]
    old, = [s for s in live_projects.sessions(folder) if not s["active"]]
    assert (old["title"], old["versions"]) == ("Agent cut", 1)
    switched = []
    ui = ReviewSession(folder, tmp_path, base=tmp_path, switched=switched.append)
    ui.execute(dict(action="switch", path=str(folder), session=old["id"]))
    assert list(session_files(folder).values()) == [agent] and switched == [folder]
    titles = {s["title"]: s["active"] for s in live_projects.sessions(folder)}
    assert titles == {"Agent cut": True, "two": False}


def test_requirements_report_and_check_exit(movie, tmp_path, monkeypatch, capsys):
    from clipflow.interfaces.commands import live_review

    rows = live_review.requirements()
    assert {"PyAV", "OpenCV", "NumPy", "FFmpeg"} <= {r["name"] for r in rows}
    assert main(["live", "--check"]) == 0
    broken = [dict(name="PyAV", required=True, ok=False, detail="No module named av", fix=live_review.REINSTALL)]
    monkeypatch.setattr(live, "requirements", lambda: broken)
    assert main(["live", "--check"]) == 1
    monkeypatch.setattr(live.sys, "platform", "win32")
    monkeypatch.setattr(live, "_desktop", lambda folder: pytest.fail("window opened"))
    assert main(["live"]) == 1
    assert "uv sync" in capsys.readouterr().err
    monkeypatch.setattr(live_review.shutil, "which", lambda name: None)
    other = tmp_path / "other.mkv"
    other.write_bytes(movie.read_bytes())
    with pytest.raises(ValueError, match="FFmpeg"):
        live_review.open_video(other, tmp_path / "output/live")


def test_settings_file_fills_only_unset_variables(tmp_path, monkeypatch):
    from clipflow.application import settings

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    codex = tmp_path / "codex"
    codex.mkdir()
    (codex / "config.toml").write_text(
        '[mcp_servers.clipflow]\ncommand = "clipflow-mcp.exe"\nenv = { CLIPFLOW_DATA_DIR = "D:/AgentData" }\n')
    monkeypatch.setenv("CODEX_HOME", str(codex))
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(ValueError):
        settings.save("CLIPFLOW_DATA_DIR", "relative")
    with pytest.raises(ValueError):
        settings.save("CLIPFLOW_BLENDER_EXE", str(tmp_path / "missing.exe"))
    with pytest.raises(ValueError):
        settings.save("PATH", str(data))
    settings.save("CLIPFLOW_DATA_DIR", str(data))
    settings.save("CLIPFLOW_SAM_CACHE", "0")
    env = {"CLIPFLOW_SAM_CACHE": "1"}
    assert settings.apply(env) == ["CLIPFLOW_DATA_DIR"]
    assert env == {"CLIPFLOW_SAM_CACHE": "1", "CLIPFLOW_DATA_DIR": str(data)}
    rows = {r["key"]: r for r in settings.describe()}
    assert rows["CLIPFLOW_DATA_DIR"]["status"] == "ok" and rows["CLIPFLOW_DATA_DIR"]["agent"] == "D:/AgentData"
    assert rows["CLIPFLOW_CACHE_DIR"]["status"] == "default"
    settings.save("CLIPFLOW_SAM_CACHE", "")
    assert settings.load() == {"CLIPFLOW_DATA_DIR": str(data)}
    (tmp_path / "settings.json").write_text("not json")
    assert settings.load() == {} and settings.apply({}) == []


def test_cli_entry_applies_settings(tmp_path, monkeypatch):
    from clipflow.application import settings

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    settings.save("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "_applied", set())
    assert main(["live", "--check"]) in (0, 1)
    import os

    assert os.environ["CLIPFLOW_CACHE_DIR"] == str(tmp_path / "cache")
    assert {r["key"]: r for r in settings.describe()}["CLIPFLOW_CACHE_DIR"]["environment"] == ""
