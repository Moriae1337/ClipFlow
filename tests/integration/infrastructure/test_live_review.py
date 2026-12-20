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
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    _tone(tmp_path / "sfxs/hit.wav")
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


def test_agent_values_move_into_the_settings_file_and_out_of_the_codex_config(tmp_path, monkeypatch):
    from clipflow.application import settings

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    codex = tmp_path / "codex"
    codex.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex))
    blender = tmp_path / "blender.exe"
    blender.write_text("")
    data, saved = tmp_path / "data", tmp_path / "saved"
    config = codex / "config.toml"
    head = '# my notes\n[other]\nkeep = 1\n\n[mcp_servers.clipflow]\ntool_timeout_sec = 2400\n'
    tail = 'command = "clipflow-mcp.exe"\nenv_vars = ["X"]\n'
    config.write_text(head + f'env = {{ CLIPFLOW_DATA_DIR = "{data.as_posix()}", CLIPFLOW_BLENDER_EXE = '
                      f'"{blender.as_posix()}", CLIPFLOW_SFX_CONFIG = "relative.toml", OTHER = "x" }}\n' + tail)
    rows = {r["key"]: r for r in settings.describe()}
    assert rows["CLIPFLOW_BLENDER_EXE"]["fix"]["move"]
    assert next(f for f in settings.features(list(rows.values())) if f["id"] == "scenes")["note"]

    result = settings.move_agent_values()
    assert sorted(result["moved"]) == ["CLIPFLOW_BLENDER_EXE", "CLIPFLOW_DATA_DIR"]
    assert list(result["kept"]) == ["CLIPFLOW_SFX_CONFIG"]  # Not a full path: left for the user.
    assert settings.load() == {"CLIPFLOW_BLENDER_EXE": str(blender), "CLIPFLOW_DATA_DIR": str(data)}
    assert config.read_text() == head + 'env = { CLIPFLOW_SFX_CONFIG = "relative.toml", OTHER = "x" }\n' + tail
    assert (codex / "config.toml.clipflow-backup").read_text().count("CLIPFLOW_BLENDER_EXE") == 1
    assert settings.agent_status()["values"] == ["CLIPFLOW_SFX_CONFIG"]

    # A value that disagrees with this file stays in the agent's config; an emptied env table goes away.
    settings.save("CLIPFLOW_CACHE_DIR", str(saved))
    config.write_text(f'[mcp_servers.clipflow]\ncommand = "x"\n\n[mcp_servers.clipflow.env]\n'
                      f'CLIPFLOW_CACHE_DIR = "{(tmp_path / "other").as_posix()}"\nCLIPFLOW_MODELS_DIR = '
                      f'"{(tmp_path / "models").as_posix()}"\n')
    result = settings.move_agent_values()
    assert result["moved"] == ["CLIPFLOW_MODELS_DIR"] and "already has" in result["kept"]["CLIPFLOW_CACHE_DIR"]
    assert "MODELS" not in config.read_text() and "CLIPFLOW_CACHE_DIR" in config.read_text()

    # An unfamiliar layout is never rewritten.
    odd = f'mcp_servers.clipflow.command = "x"\nmcp_servers.clipflow.env.CLIPFLOW_BANDIT_DIR = "{data.as_posix()}"\n'
    config.write_text(odd)
    with pytest.raises(ValueError, match="unusual layout"):
        settings.move_agent_values()
    assert config.read_text() == odd


def test_keyless_features_report_models_and_free_sources():
    from clipflow.application import settings

    found = {f["id"]: f for f in settings.features(settings.describe())}
    assert "ffmpeg" not in found  # The installer brings FFmpeg.
    assert found["openverse"]["group"] == "online" and found["openverse"]["state"] == "ready"
    assert found["semantic"]["label"] == "MiniLM" and found["semantic"]["purpose"]
    assert {f["group"] for f in found.values()} == {"local", "online"}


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


def test_settings_report_where_tools_are_really_found(tmp_path, monkeypatch):
    from clipflow.application import settings

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for key in settings.KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "_applied", set())
    data = tmp_path / "data"
    (data / "models/clap").mkdir(parents=True)
    (data / "models/clap/model.bin").write_bytes(b"weights")
    (data / "models/segmentation").mkdir()
    monkeypatch.setattr(settings, "_CHECKOUT_MODELS", tmp_path / "no-checkout-models")
    settings.save("CLIPFLOW_DATA_DIR", str(data))
    rows = {r["key"]: r for r in settings.describe(base=tmp_path)}
    assert rows["CLIPFLOW_CLAP_DIR"]["state"] == "ready"
    # An empty model folder is not a model.
    assert rows["CLIPFLOW_SAM_DIR"]["state"] == "missing"
    assert rows["CLIPFLOW_SAM_DIR"]["where"] == str(data / "models/segmentation")
    assert rows["CLIPFLOW_BLENDER_EXE"]["state"] == "off" and rows["CLIPFLOW_BLENDER_EXE"]["impact"]
    assert rows["CLIPFLOW_SFX_CONFIG"]["state"] == "builtin"
    assert rows["CLIPFLOW_SAM_CACHE"]["state"] == "ready"
    assert all(r["purpose"] for r in rows.values())

    # Each row says what is used, where it comes from, and whether anything needs doing.
    assert rows["CLIPFLOW_DATA_DIR"]["health"] == "ready" and rows["CLIPFLOW_DATA_DIR"]["source"] == "saved here"
    assert rows["CLIPFLOW_CLAP_DIR"]["source"] == "follows the data folder"
    assert rows["CLIPFLOW_CLAP_DIR"]["used"] == str(data / "models/clap")
    assert rows["CLIPFLOW_SFX_CONFIG"]["health"] == "ready"
    assert rows["CLIPFLOW_NODE_EXE"]["health"] == "optional" and rows["CLIPFLOW_NODE_EXE"]["fix"] is None
    sam = rows["CLIPFLOW_SAM_DIR"]
    assert sam["health"] == "attention" and sam["fix"] is None and "Not found" in sam["note"]

    # A missing model with a copy in the workspace's older model folder offers that copy.
    (tmp_path / ".clipflow-models/segmentation").mkdir(parents=True)
    (tmp_path / ".clipflow-models/segmentation/sam.pt").write_bytes(b"weights")
    sam = {r["key"]: r for r in settings.describe(base=tmp_path)}["CLIPFLOW_SAM_DIR"]
    assert sam["fix"]["value"] == str(tmp_path / ".clipflow-models/segmentation")
    settings.save("CLIPFLOW_SAM_DIR", sam["fix"]["value"])
    sam = {r["key"]: r for r in settings.describe(base=tmp_path)}["CLIPFLOW_SAM_DIR"]
    assert sam["health"] == "ready" and sam["source"] == "saved here"

    # A tool only the agent's config knows is ready, with a button to move it into this file.
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"")
    (tmp_path / "codex").mkdir()
    (tmp_path / "codex/config.toml").write_text(
        f"[mcp_servers.clipflow]\ncommand = 'clipflow-mcp'\nenv = {{ CLIPFLOW_BLENDER_EXE = '{blender.as_posix()}' }}\n")
    row = {r["key"]: r for r in settings.describe(base=tmp_path)}["CLIPFLOW_BLENDER_EXE"]
    assert row["health"] == "ready" and row["source"] == "the agent's config only"
    assert row["fix"] == dict(label="Move here", value=blender.as_posix(), move=True)


def _tone(path, seconds=0.5):
    import numpy as np
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(22050 * seconds)) / 22050
    soundfile.write(str(path), 0.5 * np.sin(2 * np.pi * 440 * t) * np.exp(-4 * t), 22050)


def test_library_lists_and_previews_local_assets(movie, tmp_path, monkeypatch):
    import numpy as np

    from clipflow.application import live_library

    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    _tone(tmp_path / "sfxs/impacts/punch.wav")
    (tmp_path / "overlays").mkdir()
    cv2.imwrite(str(tmp_path / "overlays/leak.png"), np.full((40, 60, 3), 200, "uint8"))
    scene = tmp_path / "output/mcp/blender-1/v002"
    scene.mkdir(parents=True)
    (tmp_path / "output/mcp/blender-1/v001").mkdir()
    (scene / "title.mp4").write_bytes(movie.read_bytes())
    recipes = tmp_path / ".clipflow-library/sfx-recipes"
    recipes.mkdir(parents=True)
    (recipes / "a.json").write_text(json.dumps({"name": "Rising air", "sources": {"shared:sfx/a/b.wav": {}}}))
    lib = live_library.Library(tmp_path)
    counts = {c["id"]: c["count"] for c in lib.counts(refresh=True)}
    assert counts["sounds"] == 2 and counts["overlays"] == 1 and counts["blender"] == 1
    assert counts["effects"] > 20 and counts["transitions"] > 10 and counts["hyperframes"] == 0
    assert "No typography scenes" in lib.page("hyperframes")["empty"]
    assert lib.page("sounds", "punch")["total"] == 1 and lib.page("sounds", "nothing")["empty"]
    blender, = lib.page("blender")["items"]
    assert (blender["title"], blender["meta"]) == ("title", "2 versions  workspace")
    previews = tmp_path / "previews"
    for category in ("effects", "transitions", "blender", "overlays"):
        item = lib.page(category)["items"][0]
        assert Path(live_library.preview(lib, category, item["key"], previews)["image"]).is_file()
    sound = next(i for i in lib.page("sounds")["items"] if i["kind"] == "sound")
    shown = live_library.preview(lib, "sounds", sound["key"], previews)
    assert shown["playable"] and cv2.imread(shown["image"]).shape == (120, 448, 3)
    recipe = next(i for i in lib.page("sounds")["items"] if i["kind"] == "recipe")
    assert live_library.preview(lib, "sounds", recipe["key"], previews)["layers"] == ["b.wav"]
    with pytest.raises(ValueError):
        live_library.preview(lib, "sounds", str(tmp_path / "secret.wav"), previews)


def test_library_motion_plays_effects_on_the_sample_or_your_clip(movie, tmp_path, monkeypatch):
    import numpy as np

    from clipflow.application import settings
    from clipflow.application.editing.vfx_catalog import builtins

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.delenv(settings.PREVIEW_VIDEO, raising=False)
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)

    # The built-in clip: 01 then 02, three seconds; a stack effect changes every frame.
    clip = ui.execute(dict(action="library_motion", key="bezier_warp"))
    assert clip["sample"] == "built-in sample" and not clip["custom"] and clip["fps"] == 24
    assert len(clip["plain"]) == len(clip["treated"]) == 72 and clip["plain"][0].shape == (270, 480, 3)
    assert all(not np.array_equal(a, b) for a, b in zip(clip["plain"], clip["treated"]))
    assert not np.array_equal(clip["plain"][0], clip["plain"][40])  # The two shots differ.

    # A transition changes only the frames around the cut in the middle.
    key = next(card.key for card in builtins() if card.route == "transition")
    cut = ui.execute(dict(action="library_motion", category="transitions", key=key))
    changed = [i for i, (a, b) in enumerate(zip(cut["plain"], cut["treated"])) if not np.array_equal(a, b)]
    assert changed and changed[0] < 36 <= changed[-1] and (0 not in changed or 71 not in changed)

    # Your own clip from settings replaces the sample; a moved file falls back to the built-in one.
    settings.save(settings.PREVIEW_VIDEO, str(movie))
    own = ui.execute(dict(action="library_motion", key="bezier_warp"))
    assert own["custom"] and own["sample"] == movie.name and len(own["plain"]) == 48
    assert own["plain"][0].shape == (270, 480, 3)
    rows = {row["key"]: row for row in settings.describe(tmp_path)}
    assert rows[settings.PREVIEW_VIDEO]["state"] == "ready"
    moved = tmp_path / "moved.mp4"
    movie.rename(moved)
    assert not ui.execute(dict(action="library_motion", key="bezier_warp"))["custom"]
    rows = {row["key"]: row for row in settings.describe(tmp_path)}
    assert rows[settings.PREVIEW_VIDEO]["state"] == "missing"


def test_library_plays_every_kind(movie, tmp_path, monkeypatch):
    import numpy as np
    import soundfile

    from clipflow.application import live_library

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    for name in ("CLIPFLOW_DATA_DIR", "CLIPFLOW_PREVIEW_VIDEO"):
        monkeypatch.delenv(name, raising=False)
    tone = np.sin(np.arange(44100) / 44100 * 2 * np.pi * 220) * 0.4
    (tmp_path / "sfxs").mkdir()
    soundfile.write(str(tmp_path / "sfxs/hit.wav"), tone[:8000], 44100)
    for folder in ("edit", "music", "output/old", "docs"):
        (tmp_path / folder).mkdir(parents=True)
        soundfile.write(str(tmp_path / folder / "song.wav"), tone, 44100)
    (tmp_path / "overlays").mkdir()
    cv2.imwrite(str(tmp_path / "overlays/glow.png"), np.full((40, 60, 4), (0, 120, 255, 128), "uint8"))
    (tmp_path / "overlays/leak.mp4").write_bytes(movie.read_bytes())
    (tmp_path / "overlays/words.ass").write_text(
        "[Script Info]\nPlayResX: 480\nPlayResY: 270\n\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, Alignment\nStyle: Default,Arial,40,&H0000FFFF,2\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:02:00.00,0:02:03.00,Default,,0,0,0,,Late line\n", encoding="utf8")
    recipes = tmp_path / ".clipflow-library/sfx-recipes"
    recipes.mkdir(parents=True)
    event = dict(path="sfxs/hit.wav", at=-0.05, offset=0.0, duration=0.15, level_db=-12.0)
    track = dict(name="Hit", role="sfx", events=[event], envelope=[], effects=[])
    (recipes / "a.json").write_text(json.dumps(dict(name="Hit stack", sources={}, tracks=[track])))
    (recipes / "b.json").write_text(json.dumps(dict(name="Lost layer", sources={}, tracks=[
        dict(track, events=[dict(event, path="sfxs/gone.wav")])])))
    scene = tmp_path / "output/mcp/graphics-1/v001"
    scene.mkdir(parents=True)
    (scene / "title.mp4").write_bytes(movie.read_bytes())
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)

    def item(category, title):
        page = ui.execute(dict(action="library", category=category, refresh=True))
        row = next(r for r in page["items"] if r["title"] == title)
        return ui.execute(dict(action="library_item", category=category, key=row["key"]))

    # Songs next to projects and in music/ are listed; generated output and code folders are not.
    music = ui.execute(dict(action="library", category="music", refresh=True))["items"]
    assert sorted(Path(r["path"]).parent.name for r in music) == ["edit", "music"]
    song = item("music", "song")
    assert song["play"] == "audio" and song["playable"] and cv2.imread(song["image"]).shape == (120, 448, 3)
    assert item("sounds", "hit")["play"] == "audio"

    # A recipe renders to one WAV the way an edit plays it; a missing layer explains itself.
    stack = item("sounds", "Hit stack")
    assert stack["play"] == "audio" and soundfile.info(stack["media"]).duration >= 1
    assert np.abs(soundfile.read(stack["media"])[0]).max() > 0.01
    lost = item("sounds", "Lost layer")
    assert lost["play"] is None and "missing" in lost["problem"]

    # Videos play as they are; overlays play over the preview clip.
    assert item("hyperframes", "title")["play"] == "video"
    for title in ("glow", "leak", "words"):
        shown = item("overlays", title)
        assert shown["motion"] and shown["play"] is None
        clip = ui.execute(dict(action="library_motion", category="overlays", key=shown["key"]))
        assert len(clip["treated"]) == 72
        assert sum(not np.array_equal(a, b) for a, b in zip(clip["plain"], clip["treated"])) > 30, title

    # A source whose file moved stays listed with a reason instead of failing.
    (tmp_path / "overlays/glow.png").unlink()
    with pytest.raises(ValueError):
        live_library.overlay_motion(tmp_path / "overlays/glow.png", *live_library.sample_source()[::2],
                                    tmp_path / "tmp")


def test_features_give_one_state_and_one_next_step(tmp_path, monkeypatch):
    from clipflow.application import settings

    monkeypatch.setattr(settings, "_installed", lambda module: module != "sam2")
    rows = [dict(key=k, health="optional", state="off", where="", impact=f"{k} off", note="", purpose="")
            for k in settings.KEYS]
    by = {r["key"]: r for r in rows}
    by["CLIPFLOW_CLAP_DIR"].update(state="missing", health="attention", where="C:/models/clap")
    by["CLIPFLOW_BANDIT_DIR"].update(state="missing", health="attention", note="Not found in C:/models/bandit.")
    by["CLIPFLOW_BLENDER_EXE"].update(state="ready", health="ready")
    found = {f["id"]: f for f in settings.features(rows)}
    assert found["sound_search"]["state"] == "download" and found["sound_search"]["profile"] == "clap"
    assert found["masks"]["state"] == "install" and found["masks"]["missing"] == ["sam2"]
    # A missing BandIt file is downloaded; one with a found copy elsewhere is fixed by pointing at it.
    assert found["dialogue"]["state"] == "download" and found["dialogue"]["profile"] == "bandit"
    by["CLIPFLOW_BANDIT_DIR"]["fix"] = dict(label="Use the copy in D:/old", value="D:/old")
    again = {f["id"]: f for f in settings.features(rows)}["dialogue"]
    assert again["state"] == "attention" and again["note"] == "Not found in C:/models/bandit."
    assert found["scenes"]["state"] == "ready" and found["scenes"]["health"] == "ready"
    assert found["titles"]["state"] == "setup" and found["titles"]["keys"] == ["CLIPFLOW_HYPERFRAMES_CLI",
                                                                             "CLIPFLOW_NODE_EXE"]
    # Every setting a feature or section shows exists.
    shown = {k for f in settings.FEATURES for k in f[3]} | {k for keys in settings.SECTIONS.values() for k, _ in keys}
    assert shown == set(settings.KEYS)
