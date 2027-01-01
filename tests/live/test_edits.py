import json
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipflow.agent import live_launch
from clipflow.agent.mcp.workflow import workflow
from clipflow.core.workspace import Workspace
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.projects import open_video
from clipflow.live.edits.versions import publish, revisions, session_files
from clipflow.live.library import library_previews
from clipflow.live.media import FrameIndex
from clipflow.live.review import descriptions, feedback, journal
from clipflow.live.session import ReviewSession
from clipflow.setup import features, settings


@pytest.fixture
def movie(tmp_path):
    path = tmp_path / "one.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=2",
                    "-c:v", "libx264", "-bf", "3", str(path)], check=True)
    return path


def _decoded_frames(movie):
    import av

    with av.open(str(movie)) as container:
        return [frame.to_ndarray(format="bgr24") for frame in container.decode(video=0)]


def test_exact_steps_prefetch_and_release_keep_the_viewed_frame(movie):
    expected = _decoded_frames(movie)
    with closing(FrameIndex(movie)) as clock:
        clock.CACHE_BYTES = expected[0].nbytes * 5
        for index in (20, 21, 19, 4, 47, 5):
            picture = clock.pixels(index)
            assert (picture == expected[index]).all()
            clock.prefetch(index)
            assert clock._bytes <= clock.CACHE_BYTES
            if index == 20:
                assert 21 in clock._cache
        clock.release()
        assert clock._decoder is None
        assert list(clock._cache) == [5]
        assert clock.pixels(5) is picture
        assert (clock.pixels(6) == expected[6]).all()


def _open_second(movie, folder):
    second = movie.with_name("two.mp4")
    second.write_bytes(movie.read_bytes())
    return open_video(second, folder)


def test_feedback_roundtrip_survives_new_session_and_rejects_stale_reply(movie, tmp_path):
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
    state = workflow(ws, dict(op="feedback"))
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
    assert workflow(ws, dict(op="feedback"))["feedback"]["total"] == 1
    _open_second(movie, folder)
    assert workflow(ws, dict(op="feedback"))["feedback"]["total"] == 0
    assert open_video(movie, folder) == snapshot
    assert workflow(ws, dict(op="feedback"))["feedback"]["items"][0]["id"] == saved["id"]
    with pytest.raises(ValueError, match="Extra inputs"):
        workflow(ws, dict(op="feedback", run="a" * 32))


def test_variable_rate_frame_clock_uses_presentation_times(movie, tmp_path):
    output = tmp_path / "variable.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(movie), "-vf",
                    "select='lt(n,24)+not(mod(n,2))'", "-fps_mode", "vfr", str(output)], check=True)
    with closing(FrameIndex(output)) as clock:
        assert clock.metadata()["times"][25] == pytest.approx(26 / 24)
        assert len(clock.pts) == 36
        assert clock.pixels(25).shape == (90, 160, 3)


def test_each_edit_is_one_project_that_can_be_renamed(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    first = open_video(movie, folder)
    revision = next(iter(session_files(folder)))
    ui = ReviewSession(folder, tmp_path, base=tmp_path)
    ui.execute(dict(action="add", revision=revision, frame=0, text="Brighter here"))
    note, = feedback.notes(folder)
    feedback.update(folder, note["id"], note["version"], "addressed", "Raised the exposure.")
    _open_second(movie, folder)

    def projects():
        return {r["name"]: r for r in ui.execute(dict(action="projects"))["projects"]}
    rows = projects()
    assert set(rows) == {movie.stem, "two"} and rows["two"]["current"] and not rows[movie.stem]["current"]
    assert (rows[movie.stem]["to_check"], rows["two"]["to_check"]) == (1, 0)  # Notes stay with their own edit.
    old = dict(path=str(folder), session=rows[movie.stem]["session"])
    ui.execute(dict(action="rename_project", name="  Rain   duel ", **old))
    ui.execute(dict(action="rename_project", name="Second", path=str(folder), session=rows["two"]["session"]))
    rows = projects()
    assert set(rows) == {"Rain duel", "Second"} and first.is_file()
    with pytest.raises(ValueError, match="name"):
        ui.execute(dict(action="rename_project", name=" ", **old))
    with monkeypatch.context() as patch:
        patch.setattr(live_projects, "working", lambda seen: True)
        ui.execute(dict(action="switch", **old))
    assert live_projects.title(folder) == "Second"  # A working agent stays in its own edit.
    rows = projects()
    assert rows["Rain duel"]["current"]
    assert [n["text"] for n in ui.execute(dict(action="notes", revision=revision))["notes"]] == ["Brighter here"]
    ui.execute(dict(action="switch", **old))
    assert live_projects.title(folder) == "Rain duel" and ui.viewed is None


def test_delete_viewed_archive_requires_fresh_review_and_preserves_active_edit(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    live_projects.announce(folder, title="First")
    old = publish(movie, folder, why="The archived version.")
    live_projects.announce(folder, title="Second")
    new = publish(movie, folder, why="The active version.")
    ui = ReviewSession(folder, tmp_path, base=tmp_path)
    rows = ui.execute(dict(action="projects"))["projects"]
    target = dict(path=str(folder), session=next(row["session"] for row in rows if not row["active"]))
    preview = ui.execute(dict(action="project_files", **target))
    monkeypatch.setattr("clipflow.live.session._trash", lambda path: bool(path.rename(tmp_path / "trash")))
    with monkeypatch.context() as patch:
        patch.setattr(live_projects, "working", lambda seen: True)
        ui.execute(dict(action="switch", **target))
    with pytest.raises(ValueError, match="changed"):
        ui.execute(dict(action="delete_project", expected=preview, **target))
    assert old.is_file() and new.is_file()
    preview = ui.execute(dict(action="project_files", **target))
    remaining = ui.execute(dict(action="delete_project", expected=preview, **target))["projects"]
    assert ui.viewed is None and len(remaining) == 1 and remaining[0]["current"]
    assert not old.exists() and new.is_file()


def test_deleting_an_edit_takes_only_what_belongs_to_it(movie, tmp_path, monkeypatch):
    folder, bin_ = tmp_path / "output/live", tmp_path / "bin"
    live_projects.announce(folder, title="First")
    journal.begin(folder, "one", "edit_visuals.prepare_video", {}, 1.0)
    old = [publish(movie, folder, why=f"Version {i} of the first edit.") for i in (1, 2)]
    revision = next(iter(session_files(folder)))
    feedback.add(folder, revision, "Brighter", 0, 0, 0, 0)
    live_projects.announce(folder, title="Second")
    journal.begin(folder, "two", "edit_visuals.prepare_video", {}, 2.0)
    new = publish(movie, folder, why="The only version of the second edit.")
    feedback.add(folder, next(iter(session_files(folder))), "Louder", 0, 0, 0, 0)
    rows = {row["name"]: row for row in live_projects.scan(tmp_path)}
    ui = ReviewSession(folder, tmp_path, base=tmp_path)

    def ask(name):
        return ui.execute(dict(action="delete_project", path=str(folder), session=rows[name]["session"]))
    with pytest.raises(ValueError, match="Review the open project"):
        ask("Second")
    current = dict(path=str(folder), session=rows["Second"]["session"])
    plan = ui.execute(dict(action="project_files", **current))
    with pytest.raises(ValueError, match="agent is working"):
        ui.execute(dict(action="delete_project", expected=plan, **current))

    target = dict(path=str(folder), session=rows["First"]["session"])
    preview = ui.execute(dict(action="project_files", **target))
    assert preview["videos"] == list(map(str, old)) and preview["metadata"] and not preview["folders"]
    with pytest.raises(ValueError, match="files or folders changed"):
        ui.execute(dict(action="delete_project", expected=dict(preview, videos=[]), **target))
    assert all(path.exists() for path in old)

    # A trash that refuses leaves every file, note and session in place.
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    monkeypatch.setattr("clipflow.live.session._trash", lambda path: False)
    with pytest.raises(OSError, match="Nothing was deleted"):
        ask("First")
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before

    monkeypatch.setattr("clipflow.live.session._trash", lambda path: bool(path.rename(bin_)))
    seen = live_projects.agent_seen(folder)
    assert [row["name"] for row in ask("First")["projects"]] == ["Second"]
    assert {path.name for path in old} < {path.name for path in bin_.iterdir()} and movie.is_file()
    assert list(folder.glob("*.mp4")) == [new] and descriptions.read(new) and live_projects.agent_seen(folder) == seen
    assert len(list(folder.glob(".why-*"))) == len(list(folder.glob(".origin-*"))) == 1
    assert len(json.loads((folder / ".versions.json").read_text(encoding="utf8"))) == 1
    assert len(feedback.states(folder)) == 1 and [note["text"] for note in feedback.notes(folder)] == ["Louder"]
    with closing(sqlite3.connect(folder / ".journal.sqlite3")) as db:
        assert db.execute("SELECT call FROM calls").fetchall() == [("two",)]

    # The agent's own edit can go too once it is idle and another one is on screen.
    live_projects.announce(tmp_path / "output/other/output/live", title="Third")
    publish(movie, tmp_path / "output/other/output/live", why="A version in another folder.")
    ui.execute(dict(action="switch", path=str(tmp_path / "output/other/output/live")))
    with pytest.raises(ValueError, match="agent is working"):
        ask("Second")
    monkeypatch.setattr(live_projects, "AGENT_ACTIVE", 0)
    bin_ = tmp_path / "bin2"
    assert [row["name"] for row in ask("Second")["projects"]] == ["Third"]
    later = publish(movie, folder, why="The agent goes on after the deletion.")
    assert list(session_files(folder).values()) == [later]


def test_working_files_go_with_their_edit_unless_another_one_uses_them(movie, tmp_path, monkeypatch):
    folder, runs, bin_ = tmp_path / "output/live", tmp_path / "output/mcp", tmp_path / "bin"
    bin_.mkdir()

    def run(name, call=None, text="{}"):
        started = time.time()
        if call:
            journal.begin(folder, call, "prepare_audio.separate", {}, started)
        (runs / name).mkdir(parents=True)
        (runs / name / "report.json").write_text(text, encoding="utf8")
        if call:
            journal.finish(folder, call, "done", round((time.time() - started) * 1000))
        time.sleep(2.1)  # Calls this close together would be ambiguous.

    old, own, part, lent = (f"audio-{digit * 32}" for digit in "abcd")
    run(old)
    live_projects.announce(folder, title="First")
    run(own, "one")
    run(part, "two")
    run(lent, "three", json.dumps(dict(source=f"output/mcp/{part}/master.wav")))
    publish(movie, folder, why="The only version of the first edit.")
    live_projects.announce(folder, title="Second")
    run(f"cut-{'e' * 32}", "four", json.dumps(dict(audio=f"output/mcp/{lent}/master.wav")))
    publish(movie, folder, why="The only version of the second edit.")
    ui = ReviewSession(folder, tmp_path, base=tmp_path)
    rows = {row["name"]: row for row in ui.execute(dict(action="projects"))["projects"]}
    first = dict(path=str(folder), session=rows["First"]["session"])
    preview = ui.execute(dict(action="project_files", files=True, **first))
    assert preview["extra"] == 2 and preview["folders"] == [str(runs / own)]
    monkeypatch.setattr("clipflow.live.session._trash", lambda path: False)
    with pytest.raises(OSError, match="Nothing was deleted"):
        ui.execute(dict(action="delete_project", files=True, **first))
    assert (runs / own / "report.json").is_file()
    monkeypatch.setattr("clipflow.live.session._trash", lambda path: bool(path.rename(bin_ / path.name)))
    ui.execute(dict(action="delete_project", files=True, **first))
    assert {path.name for path in runs.iterdir()} == {old, part, lent, f"cut-{'e' * 32}"}
    box, = bin_.iterdir()
    assert (box / own / "report.json").is_file() and len(list(box.glob("*.mp4"))) == 1

    # An edit alone in its own folder can go with all of it, but not while another edit takes files from there.
    lone = tmp_path / "output/lone"
    live_projects.announce(lone / "output/live", title="Lone")
    publish(movie, lone / "output/live", why="The only version of the lone edit.")
    session = {row["name"]: row for row in ui.execute(dict(action="projects"))["projects"]}["Lone"]["session"]
    ask = dict(path=str(lone / "output/live"), session=session)
    preview = ui.execute(dict(action="project_files", files=True, **ask))
    assert preview["whole"] == "output/lone"
    (runs / own).mkdir()
    (runs / own / "cut.json").write_text(json.dumps(dict(video="output/lone/clip.mp4")), encoding="utf8")
    assert not ui.execute(dict(action="project_files", files=True, **ask))["folders"]
    with pytest.raises(ValueError, match="folders changed"):
        ui.execute(dict(action="delete_project", files=True, expected=preview, **ask))
    assert lone.exists()
    (runs / own / "cut.json").unlink()
    ui.execute(dict(action="delete_project", files=True, **ask))
    assert not lone.exists() and (bin_ / "lone/output/live").is_dir()


def test_settings_file_fills_only_unset_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setattr(settings, "_applied", set())
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_SAM_CACHE", "1")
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
    settings.apply()
    assert os.environ["CLIPFLOW_DATA_DIR"] == str(data) and os.environ["CLIPFLOW_SAM_CACHE"] == "1"
    assert settings.outside().keys().isdisjoint({"CLIPFLOW_DATA_DIR"})
    settings.save("CLIPFLOW_SAM_CACHE", "")
    assert settings.load() == {"CLIPFLOW_DATA_DIR": str(data)}
    (tmp_path / "settings.json").write_text("not json")
    settings.refresh()
    assert settings.load() == {} and "CLIPFLOW_DATA_DIR" not in os.environ


def _tone(path):
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(22050 // 2) / 22050
    soundfile.write(str(path), 0.5 * np.sin(2 * np.pi * 440 * t) * np.exp(-4 * t), 22050)


def test_library_lists_and_previews_local_assets(tmp_path, monkeypatch, choose_project_folder):
    from clipflow.live.library import library_data as live_library

    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    _tone(tmp_path / "mine/impacts/punch.wav")
    choose_project_folder(tmp_path / "mine")
    cv2.imwrite(str(tmp_path / "mine/leak.png"), np.full((40, 60, 3), 200, "uint8"))
    # Old JSON sound recipes stay on disk but do not appear as playable sounds.
    recipes = tmp_path / ".clipflow-library/sfx-recipes"
    recipes.mkdir(parents=True)
    (recipes / "a.json").write_text(json.dumps({"name": "Rising air", "sources": {"shared:sfx/a/b.wav": {}}}))
    lib = live_library.Library(tmp_path)
    counts = {name: len(lib.listing(name)) for name in live_library.CATEGORIES}
    assert counts["sounds"] == 1 and counts["overlays"] == 1
    assert counts["effects"] == 10
    assert lib.page("audio", "punch")["total"] == 1 and lib.page("audio", "nothing")["empty"]
    previews = tmp_path / "previews"
    for category in ("effects", "overlays"):
        item = lib.listing(category)[0]
        assert Path(library_previews.preview(lib, category, item["key"], previews)["image"]).is_file()
    sound = next(i for i in lib.listing("sounds") if i["kind"] == "sound")
    shown = library_previews.preview(lib, "sounds", sound["key"], previews)
    assert cv2.imread(shown["image"]).shape == (120, 448, 3)
    with pytest.raises(ValueError):
        library_previews.preview(lib, "sounds", str(tmp_path / "secret.wav"), previews)


def test_library_plays_every_kind(movie, tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    (tmp_path / "mine").mkdir()
    cv2.imwrite(str(tmp_path / "mine/glow.png"), np.full((40, 60, 4), (0, 120, 255, 128), "uint8"))
    (tmp_path / "mine/leak.mp4").write_bytes(movie.read_bytes())
    settings.save(settings.PROJECT_DIR, str(tmp_path / "mine"))
    _tone(tmp_path / "mine/hit.wav")
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)

    def item(category, title):
        page = ui.execute(dict(action="library", category=dict(sounds="audio", overlays="visual")[category], refresh=True))
        row = next(r for r in page["items"] if (r["source"], r["title"]) == (category, title))
        return ui.execute(dict(action="library_item", category=category, key=row["key"]))

    sound = item("sounds", "hit")
    assert sound["play"] == "audio" and cv2.imread(sound["image"]).shape == (120, 448, 3)

    # Overlays play over the preview clip.
    for title in ("glow", "leak"):
        shown = item("overlays", title)
        assert shown["motion"] and shown["play"] is None
        clip = ui.execute(dict(action="library_motion", category="overlays", key=shown["key"]))
        assert len(clip["treated"]) == 72
        assert sum(not np.array_equal(a, b) for a, b in zip(clip["plain"], clip["treated"])) > 30, title

    # A source whose file moved stays listed with a reason instead of failing.
    (tmp_path / "mine/glow.png").unlink()
    with pytest.raises(ValueError):
        library_previews.overlay_motion(tmp_path / "mine/glow.png", library_previews.sample_source()[0])


def test_features_give_one_state_and_one_next_step(monkeypatch):
    monkeypatch.setattr(features, "_installed", lambda module: module != "sam2")
    rows = [dict(key=k, health="optional", state="off", where="", impact=f"{k} off", note="", purpose="")
            for k in settings.KEYS]
    by = {r["key"]: r for r in rows}
    by["CLIPFLOW_CLAP_DIR"].update(state="missing", health="attention", where="C:/models/clap")
    by["CLIPFLOW_BANDIT_DIR"].update(state="missing", health="attention", note="Not found in C:/models/bandit.")
    by["CLIPFLOW_BLENDER_EXE"].update(state="ready", health="ready")
    found = {f["id"]: f for f in features.describe(rows)}
    assert found["sound_search"]["state"] == "download" and found["sound_search"]["profile"] == "clap"
    # Without SAM's own package the exported model is downloaded; only a missing ONNX Runtime needs an installation.
    assert found["masks"]["state"] == "download" and found["masks"]["profile"] == "sam"
    monkeypatch.setattr(features, "_installed", lambda module: module not in ("sam2", "onnxruntime"))
    bare = {f["id"]: f for f in features.describe(rows)}["masks"]
    assert bare["state"] == "install" and "onnxruntime" in bare["note"]
    monkeypatch.setattr(features, "_installed", lambda module: module != "sam2")
    assert found["dialogue"]["state"] == "download" and found["dialogue"]["profile"] == "bandit"
    assert found["scenes"]["state"] == "ready"
    assert found["titles"]["state"] == "setup" and found["titles"]["keys"] == ["CLIPFLOW_HYPERFRAMES_CLI",
                                                                             "CLIPFLOW_NODE_EXE"]
    # Every setting a feature or section shows exists.
    shown = {k for f in features.FEATURES for k in f[3]} | {k for keys in settings.SECTIONS.values() for k in keys}
    # The file, memory card and player shortcuts handle these separately.
    assert shown == set(settings.KEYS) - {
        "CLIPFLOW_SAM_CACHE", "CLIPFLOW_MEMORY",
        "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR", "CLIPFLOW_MODELS_DIR",
    }


def test_versions_keep_their_notes_when_the_folder_is_copied(tmp_path):
    import shutil

    from clipflow.live.edits.versions import revision_key

    def names(folder):
        return {key: path.name for key, path in revisions(folder).items()}

    folder = tmp_path / "edit/output/live"
    for color in ("red", "blue"):
        source = tmp_path / f"{color}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s=64x64:r=24:d=0.5",
                        "-c:v", "libx264", str(source)], check=True)
        publish(source, folder, why=f"A {color} version for the copy test.")
    before = names(folder)
    first = next(iter(before))
    feedback.add(folder, first, "Keep this", 0, 0, 0, 0)
    keys = [revision_key(path) for path in revisions(folder).values()]
    copied = tmp_path / "other/live"
    copied.mkdir(parents=True)
    # The newest version arrives first and every file gets a new time; the folder is opened halfway.
    for path in sorted(folder.iterdir(), key=lambda p: (p.suffix == ".mp4", -p.stat().st_mtime_ns)):
        shutil.copyfile(path, copied / path.name)
        revisions(copied)
    assert list(names(copied).items()) == list(before.items())
    assert [revision_key(path) for path in revisions(copied).values()] == keys
    assert [note["text"] for note in feedback.notes(copied)] == ["Keep this"]
    assert all(descriptions._file(path).is_file() for path in revisions(copied).values())
    # A file replaced in place is still a new version.
    video = next(iter(revisions(copied).values()))
    os.utime(video, ns=(1, 1))
    assert first not in revisions(copied)


def test_a_new_edit_opens_the_player_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from clipflow.live import presence

    ws, started, running = Workspace(tmp_path), [], SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(live_launch, "_opened", {})
    monkeypatch.setattr(live_launch, "_offered", set())
    monkeypatch.setattr(live_launch, "_screen", lambda env: env)
    monkeypatch.setattr(live_launch, "find_spec", lambda name: object())
    monkeypatch.setattr(live_launch.processes, "popen", lambda command, **o: started.append((command, o)) or running)
    workflow(ws, dict(op="announce", title="Switched off"))
    assert not started
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", "from-the-file")
    monkeypatch.setattr(live_launch.settings, "_applied", {"CLIPFLOW_LIBRARY_DIR"})
    workflow(ws, dict(op="announce", phrase="Only a new phrase"))
    assert not started
    workflow(ws, dict(op="announce", title="First"))
    command, options = started[0]
    assert command[-3:] == ["live", "--folder", str(ws.root / "output/live")] and options["cwd"] == ws.root
    assert "CLIPFLOW_LIBRARY_DIR" not in options["env"]  # The player reads saved settings itself.
    workflow(ws, dict(op="announce", title="Still starting"))
    running.poll = lambda: 0
    with presence.listener((ws.root / "output/live").resolve()):
        workflow(ws, dict(op="announce", title="Already on screen"))
    assert len(started) == 1
    workflow(ws, dict(op="announce", title="Closed since"))
    assert len(started) == 2

    def refuse(*args, **options):
        raise OSError("No window")

    monkeypatch.setattr(live_launch.processes, "popen", refuse)
    workflow(ws, dict(op="announce", title="Without a window"))
    assert json.loads((tmp_path / "output/live/.session.json").read_text(encoding="utf8"))["title"] == "Without a window"


def test_agent_publishes_and_describes_versions_through_the_workflow_tool(movie, tmp_path):
    ws = Workspace(tmp_path)
    why = "Warmer grade at 0.5-1.0s so the eyes read."
    shown = workflow(ws, dict(op="publish", video="one.mp4", why=why))["video"]
    assert shown.startswith("output/live/")
    assert descriptions.read(tmp_path / shown) == why
    revised = "Softer grade at 0.5-1.0s to keep the skin natural."
    assert workflow(ws, dict(op="publish", video=shown, why=revised)) == dict(video=shown)
    assert descriptions.read(tmp_path / shown) == revised
    assert len(session_files(tmp_path / "output/live")) == 1
    with pytest.raises(ValueError, match="Describe this version"):
        workflow(ws, dict(op="publish", video="one.mp4", why="better"))
    # Naming a new edit and showing its first version is one step.
    workflow(ws, dict(op="publish", video="one.mp4", why=why, title="Second look", phrase="Eyes first"))

    assert live_projects.title(tmp_path / "output/live") == "Second look"
    assert len(session_files(tmp_path / "output/live")) == 1


def test_archive_limit_never_strands_an_edit(tmp_path):
    from tests.helpers.evidence import minimal_mp4

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    (folder / "first.mp4").write_bytes(minimal_mp4(b"first"))
    first = next(iter(revisions(folder)))
    (folder / ".sessions.json").write_text(json.dumps([
        dict(title=f"Edit {n}", started=n, revisions=[first]) for n in range(1, 51)]))
    (folder / ".session.json").write_text(json.dumps(dict(title="Latest", started=51, previous=[first])))
    (folder / "latest.mp4").write_bytes(minimal_mp4(b"last"))
    live_projects.announce(folder, "Another edit")
    live_projects.restore(folder, "1.0")
    assert list(session_files(folder)) == [first]


@pytest.mark.parametrize("bad", ["description", "container"])
def test_invalid_publication_leaves_previous_session_active(movie, tmp_path, bad):
    folder = tmp_path / "output/live"
    why = "Keep the first cut for review."
    publish(movie, folder, why=why)
    original = session_files(folder)
    if bad == "container":
        movie.write_bytes(b"broken")
    with pytest.raises(ValueError):
        workflow(Workspace(tmp_path), dict(op="publish", video=movie.name, title="Rejected",
                                          why="bad" if bad == "description" else why))
    assert session_files(folder) == original
    assert not (folder / ".sessions.json").exists()


def test_malformed_ledger_row_keeps_description_on_copy(movie, tmp_path):
    import shutil

    folder = tmp_path / "output/live"
    why = "Keep this reason after a transfer."
    video = publish(movie, folder, why=why)
    copied = tmp_path / "other/live"
    shutil.copytree(folder, copied, copy_function=shutil.copyfile)
    index = copied / ".versions.json"
    ledger = json.loads(index.read_text())
    ledger["other.mp4"] = {}
    index.write_text(json.dumps(ledger))
    revisions(copied)
    assert descriptions.read(copied / video.name) == why


def test_same_size_replacement_is_checked_again(tmp_path):
    from tests.helpers.evidence import minimal_mp4

    video = tmp_path / "first.mp4"
    video.write_bytes(minimal_mp4(b"frame"))
    assert revisions(tmp_path)
    stamp = video.stat().st_mtime_ns
    other = tmp_path / "other.part"
    other.write_bytes(bytes(video.stat().st_size))
    os.utime(other, ns=(stamp, stamp))
    other.replace(video)
    assert not revisions(tmp_path)


def test_replacement_does_not_inherit_old_notes(tmp_path):
    from tests.helpers.evidence import minimal_mp4

    path = tmp_path / "a.mp4"
    path.write_bytes(minimal_mp4(b"first"))
    first = next(iter(revisions(tmp_path)))
    stamp = path.stat().st_mtime_ns
    other = tmp_path / "replacement"
    other.write_bytes(minimal_mp4(b"other"))
    os.utime(other, ns=(stamp, stamp))
    other.replace(path)
    assert first not in revisions(tmp_path)


def test_truncated_extended_box_is_not_a_finished_movie(tmp_path):
    from tests.helpers.evidence import minimal_mp4

    video = tmp_path / "cut.mp4"
    video.write_bytes(minimal_mp4(b"frame") + b"\0\0\0\1free")
    assert not revisions(tmp_path)


def test_deletion_review_rejects_same_size_work_change(movie, tmp_path, monkeypatch):
    project = tmp_path / "output/work/scene"
    folder = project / "output/live"
    publish(movie, folder, why="Check the project before deletion.")
    ui = ReviewSession(tmp_path / "output/live", tmp_path, base=tmp_path)
    (project / "work.txt").write_text("first")
    target = dict(path=str(folder), session="0.0", files=True)
    preview = ui.execute(dict(action="project_files", **target))
    assert preview["whole"] == "output/work/scene"
    replacement = project / "next.txt"
    replacement.write_text("later")
    replacement.replace(project / "work.txt")
    monkeypatch.setattr("clipflow.live.session._trash", lambda path: pytest.fail("Stale deletion review"))
    with pytest.raises(ValueError, match="changed"):
        ui.execute(dict(action="delete_project", expected=preview, **target))


def test_other_edit_keeps_nested_dependencies(movie, tmp_path):
    folder = tmp_path / "output/work/scene/output/live"
    publish(movie, folder, why="Keep all referenced work files.")
    publish(movie, tmp_path / "output/live", why="Another cut using these files.")
    script = tmp_path / "output/work/another/cut.py"
    script.parent.mkdir(parents=True)
    script.write_text('video = "output/work/scene/input.mp4"')
    ui = ReviewSession(tmp_path / "output/live", tmp_path, base=tmp_path)
    plan = ui.execute(dict(action="project_files", path=str(folder), session="0.0", files=True))
    assert not plan["whole"]


def test_published_snapshot_does_not_survive_failed_registration(movie, tmp_path, monkeypatch):
    import clipflow.live.edits.versions as versions

    folder = tmp_path / "output/live"
    def refuse(*args):
        raise OSError("Disk full")
    monkeypatch.setattr(versions, "link_snapshot", refuse)
    with pytest.raises(OSError, match="Disk full"):
        publish(movie, folder, why="This publication cannot finish.")
    assert not revisions(folder)
    assert not list(folder.glob("*.part"))
    assert not list(folder.glob(".why-*.json"))


def test_broken_alias_does_not_block_republishing(movie, tmp_path):
    folder = tmp_path / "output/live"
    publish(movie, folder, why="Check the original alias file.")
    alias, = folder.glob(".origin-*.json")
    alias.write_text("{")
    result = workflow(Workspace(tmp_path), dict(op="publish", video=movie.name, why="Fix a broken origin record."))
    assert (tmp_path / result["video"]).is_file()
    assert json.loads(alias.read_text())


def test_failed_description_is_rolled_back(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"

    def fail(*args):
        raise OSError("No space for description")

    monkeypatch.setattr(descriptions, "describe", fail)
    with pytest.raises(OSError, match="No space"):
        publish(movie, folder, why="Visible only after successful publication.")
    assert not revisions(folder)
    assert not list(folder.glob(".origin-*"))


def test_existing_live_rejects_incomplete_video(tmp_path):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    (folder / "bad.mp4").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="finished"):
        workflow(Workspace(tmp_path), dict(op="publish", video="output/live/bad.mp4",
                                          why="Should not describe a broken video."))
    assert not list(folder.glob(".why-*"))


def test_name_portability():
    from pathlib import PureWindowsPath

    from clipflow.live.edits.versions import file_name

    for title in ("aux", "COM1", "NUL.notes", "LPT1."):
        assert not PureWindowsPath(file_name(title)).is_reserved()


def test_damaged_history_is_not_overwritten(movie, tmp_path):
    folder = tmp_path / "output/live"
    publish(movie, folder, why="Keep the current review visible.")
    old = session_files(folder)
    history = folder / ".sessions.json"
    history.write_text("[{")
    with pytest.raises(ValueError, match="history"):
        live_projects.announce(folder, "Next")
    assert history.read_text() == "[{"
    assert session_files(folder) == old


def test_trash_exception_restores_files(movie, tmp_path):
    from clipflow.live.edits import project_files

    folder = tmp_path / "output/live"
    version = publish(movie, folder, why="Restore this version on failure.")

    def unavailable(path):
        raise RuntimeError("Trash unavailable")

    with pytest.raises(RuntimeError, match="Trash unavailable"):
        project_files.delete(folder, "0.0", unavailable)
    assert version.is_file() and descriptions.read(version)


def test_shared_live_snapshots_preserve_order_notes_and_independent_source(movie, tmp_path):
    folder = tmp_path / "output/live"
    original = movie.read_bytes()
    first = publish(movie, folder, why="First version for review.")
    key = next(iter(session_files(folder)))
    feedback.add(folder, key, "Keep this", 0, 0, 0, 0)
    movie.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    second = publish(movie, folder, why="Change one byte only.")
    movie.write_bytes(original)
    third = publish(movie, folder, why="Restore the original cut.")
    from clipflow.live.edits.project_files import inventory

    assert first.samefile(third) and not first.samefile(second) and not first.samefile(movie)
    assert inventory([first, second, third])[0] == 2 * len(original)
    assert inventory([first])[0] == 0
    assert list(session_files(folder).values()) == [first, second, third]
    assert [row["note"] for row in journal.entries(folder) if row["kind"] == "version"] == [
        "First version for review.", "Change one byte only.", "Restore the original cut."]
    assert feedback.notes(folder)[0]["video"] == first.name
    movie.write_bytes(b"overwritten")
    first.unlink()
    assert third.read_bytes() == original
    assert descriptions.read(third) == "Restore the original cut."


def test_shared_snapshot_falls_back_without_links(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    first = publish(movie, folder, why="Check the first version.")

    def unsupported(*args, **kwargs):
        raise OSError("Links unavailable")

    if os.name == "nt":
        monkeypatch.setattr(os, "link", unsupported)
    second = publish(movie, folder, why="Check another published version.")
    assert first.read_bytes() == second.read_bytes()
    if os.name == "nt":
        assert not first.samefile(second)
    assert len(session_files(folder)) == 2
