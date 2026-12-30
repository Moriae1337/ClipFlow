"""Exercise Live navigation, immutable anchors and feedback across MCP turns."""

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

from clipflow.agent import live_command as live
from clipflow.agent.edit_workflow import workflow
from clipflow.cli import main
from clipflow.core.workspace import Workspace
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.open_video import open_video
from clipflow.live.edits.versions import publish, revisions, session_files
from clipflow.live.frame_index import FrameIndex
from clipflow.live.library import library_previews
from clipflow.live.review import descriptions, feedback, journal
from clipflow.live.session import project_requests
from clipflow.live.session.review_session import ReviewSession
from clipflow.setup import agents, settings

WHY = "A test version for the Live replay."
QT_RUN = "clipflow.live.window.main.run"  # The window itself is tested in test_live_qt.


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


def test_keyframe_decode_and_project_reopen(movie, tmp_path, monkeypatch):
    folder = tmp_path / "output/live"
    monkeypatch.setattr(QT_RUN, lambda folder, base=None: 0)
    assert main(["live", str(movie), "--project", str(tmp_path)]) == 0
    assert main(["live", "--project", str(tmp_path)]) == 0
    assert open_video(movie, folder) in session_files(folder).values()
    assert len(session_files(folder)) == 1
    with closing(FrameIndex(movie)) as clock:
        assert clock.metadata()["count"] == 48
        assert clock.times[24] == 1
        expected = _decoded_frames(movie)
        for i in (47, 11, 10, 0):
            assert (clock.pixels(i) == expected[i]).all()


def test_interrupted_seek_can_continue_or_go_back(movie):
    expected = _decoded_frames(movie)
    with closing(FrameIndex(movie)) as clock:
        assert clock.pixels(20, cancelled=lambda: True) is None
        assert (clock.pixels(21) == expected[21]).all()
        assert clock.pixels(28, cancelled=lambda: True) is None
        assert (clock.pixels(3) == expected[3]).all()


@pytest.mark.parametrize("interval, targets, expected_seeks", [
    (12, (1, 25, 34, 36, 37), [1, 25]),
    (96, (1, 60, 69), [1]),
])
def test_forward_jump_uses_a_nearer_keyframe_but_steps_keep_decoding(tmp_path, monkeypatch, interval, targets, expected_seeks):
    path = tmp_path / "keyframes.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24:duration=3",
                    "-c:v", "libx264", "-bf", "3", "-g", str(interval), "-sc_threshold", "0", str(path)], check=True)
    expected = _decoded_frames(path)
    with closing(FrameIndex(path)) as clock:
        seeks = []
        seek = clock._seek

        def track(index):
            seeks.append(index)
            seek(index)

        monkeypatch.setattr(clock, "_seek", track)
        for i in targets:
            assert (clock.pixels(i) == expected[i]).all()
        assert seeks == expected_seeks


def test_reverse_steps_keep_the_native_frames_ahead_of_the_cursor(movie):
    expected = _decoded_frames(movie)
    with closing(FrameIndex(movie)) as clock:
        assert (clock.pixels(23) == expected[23]).all()
        clock.CACHE_BYTES = clock._bytes  # One BGR picture and eleven padded native frames.
        for index in range(22, 11, -1):
            assert (clock.pixels(index) == expected[index]).all()
            assert clock._decoder[2] == 23  # All twelve frames came from a single decode.
            assert clock._bytes <= clock.CACHE_BYTES


def test_reverse_prefetch_yields_to_steps_and_resumes_without_another_seek(movie, monkeypatch):
    expected = _decoded_frames(movie)
    with closing(FrameIndex(movie)) as clock:
        clock.pixels(44)
        clock.CACHE_BYTES = clock._bytes
        for index in range(43, 39, -1):
            clock.pixels(index)
        clock.prefetch_back(40, lambda: clock._decoder[2] == 4)
        assert clock._decoder[2] == 4
        monkeypatch.setattr(clock, "_seek", lambda _: pytest.fail("Repeated the backward seek."))
        assert (clock.pixels(39) == expected[39]).all()
        clock.prefetch_back(39, lambda: False)
        assert clock._decoder[2] == 32
        for index in range(38, 27, -1):
            assert (clock.pixels(index) == expected[index]).all()
            assert clock._bytes <= clock.CACHE_BYTES
        clock.prefetch_back(28, lambda: True)
        clock.release()
        assert list(clock._cache) == [28]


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


def test_nested_live_project_and_non_mp4_input(movie, tmp_path):
    root = tmp_path / "older"
    container = tmp_path / "older.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(movie), "-c", "copy", str(container)], check=True)
    folder = root / "output/live"
    snapshot = open_video(container, folder)
    with closing(FrameIndex(snapshot)) as clock:
        assert clock.metadata()["count"] == 48
    assert all(a.tobytes() == b.tobytes() for a, b in zip(_decoded_frames(container), _decoded_frames(snapshot), strict=True))
    revision = next(iter(session_files(folder)))
    feedback.add(folder, revision, "Keep this", 0, 0, 0, 0, {})
    ws = Workspace(tmp_path)
    page = workflow(ws, dict(op="feedback", live_project="older"))["feedback"]
    assert page["initial"] == page["latest"] == snapshot.relative_to(tmp_path).as_posix()
    assert page["items"][0]["video"] == page["initial"]
    with pytest.raises(ValueError):
        workflow(ws, dict(op="feedback", live_project=".."))


@pytest.mark.parametrize("name", ["preview.mp4", "final-cut.mp4"])
def test_recut_suggestion_requires_one_matching_continuous_range(movie, tmp_path, name):
    root = tmp_path / "project"
    root.mkdir()
    video = root / name
    video.write_bytes(movie.read_bytes())
    clip = dict(source_start=2, source_end=3, timeline_start=0, timeline_end=1, speed=1)
    clips = [dict(clip, asset_path="a.mp4"), dict(clip, asset_path="b.mp4", timeline_start=1, timeline_end=2)]
    project = dict(fps=24, edit=dict(music_path="bed.wav", music_end=2, clips=clips))
    (root / "project.json").write_text(json.dumps(project))
    (root / "report.json").write_text(json.dumps(dict(output=name, start=0, end=48, total=48)))
    folder = tmp_path / "output/live"
    snapshot = publish(video, folder, why=WHY)
    info = feedback.read_navigation(snapshot)
    anchors, = folder.glob(".anchors-*.json")
    assert set(json.loads(anchors.read_text())) == {"segments", "frames", "fps"}
    assert [shot["first"] for shot in info["segments"]] == [0, 24]
    legacy = anchors.with_name(anchors.name.replace(".anchors-", ".cuts-"))
    legacy.write_text(json.dumps(dict(info, cuts=[24])))
    anchors.unlink()
    assert feedback.read_navigation(snapshot) == info
    assert feedback.anchor(info, 23, 24) is None
    mark = feedback.anchor(info, 1, 6)
    assert mark["source"] == "a.mp4"
    moved = dict(info["segments"][0], first=24, stop=48)
    assert feedback.locate(dict(segments=[moved]), mark) == dict(frame=25, end_frame=30)
    assert feedback.locate(dict(segments=[moved, moved]), mark) is None
    assert feedback.locate(dict(segments=[]), mark) is None

    # A script can replace this video without rewriting the old project and report.
    parts = root / f".{video.stem}.parts"
    parts.mkdir()
    stamp = video.stat()
    (parts / "parts.json").write_text(json.dumps(dict(video=[stamp.st_size, stamp.st_mtime_ns])))
    assert not feedback.navigation(video)
    video.write_bytes(b"new project render")
    assert feedback.navigation(video) == info


def test_unreadable_feedback_store_does_not_block_hooks(movie, tmp_path):
    folder = tmp_path / "output/live"
    open_video(movie, folder)
    (folder / feedback.DB).write_bytes(b"not a database" * 100)
    ws = Workspace(tmp_path)
    assert workflow(ws, dict(op="event", event="UserPromptSubmit", session_id="a", turn_id="b")) == {}


def _preview_project(root, movie):
    project = root / "output/mcp/project-1"
    project.mkdir(parents=True)
    (project / "preview.mp4").write_bytes(movie.read_bytes())
    (project / "report.json").write_text("{}")


def test_project_scan_hides_scratch_and_seeds_previews(movie, tmp_path):
    publish(movie, tmp_path / "output/live", why=WHY)
    publish(movie, tmp_path / "output/pytest-01/output/live", why=WHY)
    publish(movie, tmp_path / "output/work/storm/output/live", why=WHY)
    _preview_project(tmp_path / "output/older", movie)
    (tmp_path / "output/empty").mkdir()
    rows = {r["name"]: r for r in live_projects.scan(tmp_path)}
    assert set(rows) == {"Untitled", "pytest-01", "older", "storm"}  # The default title says less than the folder.
    assert (rows["older"]["kind"], rows["older"]["versions"]) == ("previews", 1)
    assert (rows["storm"]["place"], rows["Untitled"]["place"]) == ("output/work/storm", "output/live")
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)
    (tmp_path / "tmp").mkdir()
    with pytest.raises(ValueError):
        ui.execute(dict(action="switch", path=str(tmp_path / "elsewhere/output/live")))
    result = ui.execute(dict(action="switch", path=rows["older"]["live"]))
    assert result["name"] == "older" and ui.folder == Path(rows["older"]["live"])
    assert len(session_files(ui.folder)) == 1


def test_each_edit_is_one_project_that_can_be_renamed(movie, tmp_path):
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
    ui.execute(dict(action="switch", **old))
    assert live_projects.title(folder) == "Second"  # Looking at an edit leaves the agent where it was.
    rows = projects()
    assert rows["Rain duel"]["current"]
    assert [n["text"] for n in ui.execute(dict(action="notes", revision=revision))["notes"]] == ["Brighter here"]
    ui.execute(dict(action="resume", **old))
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
    monkeypatch.setattr(project_requests, "_trash", lambda path: bool(path.rename(tmp_path / "trash")))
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
    journal.begin(folder, "one", "edit_visuals.render", {}, 1.0)
    old = [publish(movie, folder, why=f"Version {i} of the first edit.") for i in (1, 2)]
    revision = next(iter(session_files(folder)))
    feedback.add(folder, revision, "Brighter", 0, 0, 0, 0, {})
    live_projects.announce(folder, title="Second")
    journal.begin(folder, "two", "edit_visuals.render", {}, 2.0)
    new = publish(movie, folder, why="The only version of the second edit.")
    feedback.add(folder, next(iter(session_files(folder))), "Louder", 0, 0, 0, 0, {})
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
    monkeypatch.setattr(project_requests, "_trash", lambda path: False)
    with pytest.raises(OSError, match="Nothing was deleted"):
        ask("First")
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before

    monkeypatch.setattr(project_requests, "_trash", lambda path: bool(path.rename(bin_)))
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


def test_delivery_removes_only_replaced_previews_of_its_own_edit(tmp_path):
    from clipflow.live.edits import project_files

    folder, runs = tmp_path / "output/live", tmp_path / "output/mcp"
    foreign, old, noted, running, final = (f"project-{digit * 32}" for digit in "abcde")
    live_projects.announce(folder, title="Mine")
    now = time.time()
    for number, name in enumerate((foreign, old, noted, running, final)):
        started = now - 100 + 10 * number  # Every render has a call of its own, except the foreign one.
        run = runs / name
        run.mkdir(parents=True)
        for file in ("project.json", "report.json", "preview.mp4")[:1 if name == running else 3]:
            (run / file).write_text("{}", encoding="utf8")
        if name == running:
            (run / "preview.mp4").write_bytes(b"partial")
        os.utime(run, (started + 1, started + 1))
        if name != foreign:
            journal.begin(folder, name, "edit_visuals.render", {}, started)
            journal.finish(folder, name, "done", 2000)
    notes = tmp_path / "output/work/V1/README.md"
    notes.parent.mkdir(parents=True)
    notes.write_text(f"The base render is output/mcp/{noted}/preview.mp4", encoding="utf8")
    report = project_files.remove_old_previews(tmp_path, keep=f"output/mcp/{final}/preview.mp4")
    assert report["removed"] == 1
    assert {path.parent.name for path in runs.glob("*/preview.mp4")} == {foreign, noted, running, final}
    assert (runs / old / "project.json").is_file()  # It can be rendered again.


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
    monkeypatch.setattr(project_requests, "_trash", lambda path: False)
    with pytest.raises(OSError, match="Nothing was deleted"):
        ui.execute(dict(action="delete_project", files=True, **first))
    assert (runs / own / "report.json").is_file()
    monkeypatch.setattr(project_requests, "_trash", lambda path: bool(path.rename(bin_ / path.name)))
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


def test_sessions_are_archived_and_restored(movie, tmp_path, monkeypatch):
    monkeypatch.setattr(QT_RUN, lambda folder, base=None: 0)
    folder = tmp_path / "output/live"
    assert main(["live", "--folder", str(folder), "--begin", "Agent cut"]) == 0
    agent = publish(movie, folder, why=WHY)
    imported = _open_second(movie, folder)
    assert list(session_files(folder).values()) == [imported]
    old, = [s for s in live_projects.sessions(folder) if not s["active"]]
    assert (old["title"], old["versions"]) == ("Agent cut", 1)
    switched = []
    ui = ReviewSession(folder, tmp_path, base=tmp_path, switched=switched.append)
    ui.execute(dict(action="switch", path=str(folder), session=old["id"]))
    assert list(session_files(folder, ui.viewed).values()) == [agent] and switched == [folder]
    # A version the agent publishes while another edit is on screen stays in the agent's own edit.
    later = publish(movie, folder, why="A second version of the imported edit.")
    assert list(session_files(folder).values()) == [imported, later]
    assert list(session_files(folder, ui.viewed).values()) == [agent] and ui.agent_elsewhere() == folder
    ui.execute(dict(action="follow_agent"))
    assert ui.viewed is None and ui.agent_elsewhere() is None
    ui.execute(dict(action="resume", path=str(folder), session=old["id"]))
    assert list(session_files(folder).values()) == [agent]
    titles = {s["title"]: s["active"] for s in live_projects.sessions(folder)}
    assert titles == {"Agent cut": True, "two": False}


def test_requirements_report_and_check_exit(movie, tmp_path, monkeypatch, capsys):
    from clipflow.live import requirements as checks
    from clipflow.live.edits import open_video as opening

    rows = checks.requirements()
    assert {"PyAV", "OpenCV", "NumPy", "FFmpeg"} <= {r["name"] for r in rows}
    assert main(["live", "--check"]) == 0
    broken = [dict(name="PyAV", required=True, ok=False, detail="No module named av", fix=checks.REINSTALL)]
    monkeypatch.setattr(live, "requirements", lambda **kwargs: broken)
    assert main(["live", "--check"]) == 1
    monkeypatch.setattr(QT_RUN, lambda folder, base=None: pytest.fail("window opened"))
    assert main(["live"]) == 1
    assert "uv sync" in capsys.readouterr().err
    monkeypatch.setattr(opening.shutil, "which", lambda name: None)
    other = tmp_path / "other.mkv"
    other.write_bytes(movie.read_bytes())
    with pytest.raises(ValueError, match="FFmpeg"):
        opening.open_video(other, tmp_path / "output/live")


def test_settings_file_fills_only_unset_variables(tmp_path, monkeypatch):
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
                      f'"{blender.as_posix()}", CLIPFLOW_NODE_EXE = "relative.exe", OTHER = "x" }}\n' + tail)
    rows = {r["key"]: r for r in settings.describe()}
    assert rows["CLIPFLOW_BLENDER_EXE"]["fix"]["move"]
    assert next(f for f in settings.features(list(rows.values())) if f["id"] == "scenes")["note"]

    result = settings.move_agent_values()
    assert sorted(result["moved"]) == ["CLIPFLOW_BLENDER_EXE", "CLIPFLOW_DATA_DIR"]
    assert list(result["kept"]) == ["CLIPFLOW_NODE_EXE"]  # Not a full path: left for the user.
    assert settings.load() == {"CLIPFLOW_BLENDER_EXE": str(blender), "CLIPFLOW_DATA_DIR": str(data)}
    assert config.read_text() == head + 'env = { CLIPFLOW_NODE_EXE = "relative.exe", OTHER = "x" }\n' + tail
    assert (codex / "config.toml.clipflow-backup").read_text().count("CLIPFLOW_BLENDER_EXE") == 1
    assert agents.codex_status(settings.KEYS)["values"] == ["CLIPFLOW_NODE_EXE"]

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


def test_cli_entry_applies_settings(tmp_path, monkeypatch):
    from clipflow.setup import api_keys

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    settings.save("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "_applied", set())
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR")  # As in a fresh process: only the file has it.
    monkeypatch.setattr(api_keys, "apply", lambda: pytest.fail("Live startup must not wait for service keys"))
    assert main(["live", "--check"]) in (0, 1)

    assert os.environ["CLIPFLOW_CACHE_DIR"] == str(tmp_path / "cache")
    assert {r["key"]: r for r in settings.describe()}["CLIPFLOW_CACHE_DIR"]["environment"] == ""


def _isolate_settings(tmp_path, monkeypatch):

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    for key in settings.KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "_applied", set())


def test_settings_report_where_tools_are_really_found(tmp_path, monkeypatch):
    _isolate_settings(tmp_path, monkeypatch)
    data = tmp_path / "data"
    (data / "models/clap").mkdir(parents=True)
    (data / "models/clap/model.bin").write_bytes(b"weights")
    (data / "models/segmentation").mkdir()
    monkeypatch.setattr(settings, "CHECKOUT_MODELS", tmp_path / "no-checkout-models")
    settings.save("CLIPFLOW_DATA_DIR", str(data))

    def described():
        return {r["key"]: r for r in settings.describe(base=tmp_path)}

    rows = described()
    assert rows["CLIPFLOW_CLAP_DIR"]["state"] == "ready"
    # An empty model folder is not a model.
    assert rows["CLIPFLOW_SAM_DIR"]["state"] == "missing"
    assert rows["CLIPFLOW_SAM_DIR"]["where"] == str(data / "models/segmentation")
    assert rows["CLIPFLOW_BLENDER_EXE"]["state"] == "off" and rows["CLIPFLOW_BLENDER_EXE"]["impact"]
    assert rows["CLIPFLOW_PROJECT_DIR"]["state"] == "builtin"
    assert rows["CLIPFLOW_SAM_CACHE"]["state"] == "ready"
    assert all(r["purpose"] for r in rows.values())

    # Each row says what is used, where it comes from, and whether anything needs doing.
    assert rows["CLIPFLOW_DATA_DIR"]["health"] == "ready" and rows["CLIPFLOW_DATA_DIR"]["source"] == "saved here"
    assert rows["CLIPFLOW_CLAP_DIR"]["source"] == "follows the global folder"
    assert rows["CLIPFLOW_CLAP_DIR"]["used"] == str(data / "models/clap")
    assert rows["CLIPFLOW_PROJECT_DIR"]["health"] == "ready"
    assert rows["CLIPFLOW_PROJECT_DIR"]["note"] == "Not set. Only the global folder is used."
    assert rows["CLIPFLOW_NODE_EXE"]["health"] == "optional" and rows["CLIPFLOW_NODE_EXE"]["fix"] is None
    sam = rows["CLIPFLOW_SAM_DIR"]
    assert sam["health"] == "attention" and sam["fix"] is None and "Not found" in sam["note"]

    # A missing model with a copy in the workspace's older model folder offers that copy.
    (tmp_path / ".clipflow-models/segmentation").mkdir(parents=True)
    (tmp_path / ".clipflow-models/segmentation/sam.pt").write_bytes(b"weights")
    sam = described()["CLIPFLOW_SAM_DIR"]
    assert sam["fix"]["value"] == str(tmp_path / ".clipflow-models/segmentation")
    settings.save("CLIPFLOW_SAM_DIR", sam["fix"]["value"])
    sam = described()["CLIPFLOW_SAM_DIR"]
    assert sam["health"] == "ready" and sam["source"] == "saved here"

    # A tool only the agent's config knows is ready, with a button to move it into this file.
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"")
    (tmp_path / "codex").mkdir()
    (tmp_path / "codex/config.toml").write_text(
        f"[mcp_servers.clipflow]\ncommand = 'clipflow-mcp'\nenv = {{ CLIPFLOW_BLENDER_EXE = '{blender.as_posix()}' }}\n")
    row = described()["CLIPFLOW_BLENDER_EXE"]
    assert row["health"] == "ready" and row["source"] == "the agent's config only"
    assert row["fix"] == dict(label="Move here", value=blender.as_posix(), move=True)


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
    recipes = tmp_path / ".clipflow-library/sfx-recipes"
    recipes.mkdir(parents=True)
    (recipes / "a.json").write_text(json.dumps({"name": "Rising air", "sources": {"shared:sfx/a/b.wav": {}}}))
    lib = live_library.Library(tmp_path)
    counts = {name: len(lib.listing(name)) for name in live_library.CATEGORIES}
    assert counts["sounds"] == 2 and counts["overlays"] == 1
    assert counts["effects"] == 10 and counts["transitions"] == 0
    assert "No saved transitions" in lib.page("transitions")["empty"]
    assert lib.page("sounds", "punch")["total"] == 1 and lib.page("sounds", "nothing")["empty"]
    previews = tmp_path / "previews"
    for category in ("effects", "overlays"):
        item = lib.page(category)["items"][0]
        assert Path(library_previews.preview(lib, category, item["key"], previews)["image"]).is_file()
    sound = next(i for i in lib.page("sounds")["items"] if i["kind"] == "sound")
    shown = library_previews.preview(lib, "sounds", sound["key"], previews)
    assert cv2.imread(shown["image"]).shape == (120, 448, 3)
    recipe = next(i for i in lib.page("sounds")["items"] if i["kind"] == "recipe")
    assert library_previews.preview(lib, "sounds", recipe["key"], previews)["layers"] == ["b.wav"]
    with pytest.raises(ValueError):
        library_previews.preview(lib, "sounds", str(tmp_path / "secret.wav"), previews)


def test_library_motion_plays_effects_on_the_built_in_clip(tmp_path, monkeypatch):
    from clipflow.picture.effects.basic import EXAMPLES
    from clipflow.picture.effects.custom_recipes import save_custom

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)

    # The built-in clip: 01 then 02, three seconds; the grade changes every frame.
    clip = ui.execute(dict(action="library_motion", key="fx:grade"))
    assert clip["fps"] == 24
    assert len(clip["plain"]) == len(clip["treated"]) == 72 and clip["plain"][0].shape == (270, 480, 3)
    assert all(not np.array_equal(a, b) for a, b in zip(clip["plain"], clip["treated"]))
    assert not np.array_equal(clip["plain"][0], clip["plain"][40])  # The two shots differ.
    original = clip["plain"][0].copy()
    other = ui.execute(dict(action="library_motion", key="fx:shake"))
    assert other["plain"] is clip["plain"]
    assert original.dtype == np.uint8 and np.array_equal(other["plain"][0], original)

    source, cut, _ = library_previews.sample_source(compact=True)
    for name in EXAMPLES:
        plain, treated = library_previews.motion(tmp_path, "fx:" + name, source, cut)
        assert any(not np.array_equal(a, b) for a, b in zip(plain, treated)), name

    # A transition changes only the frames around the cut in the middle.
    transition = dict(duration_frames=12, mode="over", surface=dict(kind="slide"))
    key = save_custom(Workspace(tmp_path), "Slide", 24, transition, None, None, None)["id"]
    plain, treated = library_previews.motion(tmp_path, key, source, cut)
    changed = [i for i, (a, b) in enumerate(zip(plain, treated)) if not np.array_equal(a, b)]
    assert changed and changed[0] < 36 <= changed[-1] and (0 not in changed or 71 not in changed)


def test_library_fast_previews_do_not_wait_for_a_tile_or_cache_cancelled_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)
    shot = dict(kind="shot", path="pending.mp4", start=2, end=4)
    card = ui.execute(dict(action="library_item", category="footage", item=shot, use_tile=True))
    assert card["play"] == "video" and card["span"] == (2, 4) and card["image"] is None

    request = dict(action="library_motion", key="fx:grade", compact=True)
    with pytest.raises(InterruptedError):
        ui.execute(dict(request, cancelled=lambda: True))
    clip = ui.execute(request)
    assert len(clip["treated"]) == 72 and clip["treated"][0].shape == (180, 320, 3)


def test_library_plays_every_kind(movie, tmp_path, monkeypatch):
    import soundfile

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    tone = np.sin(np.arange(44100) / 44100 * 2 * np.pi * 220) * 0.4
    (tmp_path / "sfxs").mkdir()
    soundfile.write(str(tmp_path / "sfxs/hit.wav"), tone[:8000], 44100)
    (tmp_path / "mine").mkdir()
    cv2.imwrite(str(tmp_path / "mine/glow.png"), np.full((40, 60, 4), (0, 120, 255, 128), "uint8"))
    (tmp_path / "mine/leak.mp4").write_bytes(movie.read_bytes())
    recipes = tmp_path / ".clipflow-library/sfx-recipes"
    recipes.mkdir(parents=True)
    event = dict(path="sfxs/hit.wav", at=-0.05, offset=0.0, duration=0.15, level_db=-12.0)
    track = dict(name="Hit", role="sfx", events=[event], envelope=[])
    (recipes / "a.json").write_text(json.dumps(dict(name="Hit stack", sources={}, tracks=[track])))
    (recipes / "b.json").write_text(json.dumps(dict(name="Lost layer", sources={}, tracks=[
        dict(track, events=[dict(event, path="sfxs/gone.wav")])])))
    settings.save(settings.PROJECT_DIR, str(tmp_path / "mine"))
    soundfile.write(str(tmp_path / "mine/hit.wav"), tone[:8000], 44100)
    ui = ReviewSession(tmp_path / "output/live", tmp_path / "tmp", base=tmp_path)

    def item(category, title):
        page = ui.execute(dict(action="library", category=category, refresh=True))
        row = next(r for r in page["items"] if r["title"] == title)
        return ui.execute(dict(action="library_item", category=category, key=row["key"]))

    sound = item("sounds", "hit")
    assert sound["play"] == "audio" and cv2.imread(sound["image"]).shape == (120, 448, 3)

    # A recipe renders to one WAV the way an edit plays it; a missing layer explains itself.
    stack = item("sounds", "Hit stack")
    assert stack["play"] == "audio" and soundfile.info(stack["media"]).duration >= 1
    assert np.abs(soundfile.read(stack["media"])[0]).max() > 0.01
    lost = item("sounds", "Lost layer")
    assert lost["play"] is None and "missing" in lost["problem"]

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
    monkeypatch.setattr(settings, "_installed", lambda module: module != "sam2")
    rows = [dict(key=k, health="optional", state="off", where="", impact=f"{k} off", note="", purpose="")
            for k in settings.KEYS]
    by = {r["key"]: r for r in rows}
    by["CLIPFLOW_CLAP_DIR"].update(state="missing", health="attention", where="C:/models/clap")
    by["CLIPFLOW_BANDIT_DIR"].update(state="missing", health="attention", note="Not found in C:/models/bandit.")
    by["CLIPFLOW_BLENDER_EXE"].update(state="ready", health="ready")
    found = {f["id"]: f for f in settings.features(rows)}
    assert found["sound_search"]["state"] == "download" and found["sound_search"]["profile"] == "clap"
    # Without SAM's own package the exported model is downloaded; only a missing ONNX Runtime needs an installation.
    assert found["masks"]["state"] == "download" and found["masks"]["profile"] == "sam"
    monkeypatch.setattr(settings, "_installed", lambda module: module not in ("sam2", "onnxruntime"))
    bare = {f["id"]: f for f in settings.features(rows)}["masks"]
    assert bare["state"] == "install" and bare["missing"] == ["onnxruntime"]
    monkeypatch.setattr(settings, "_installed", lambda module: module != "sam2")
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
    # The file, memory card and player shortcuts handle these separately.
    assert shown == set(settings.KEYS) - {
        "CLIPFLOW_SAM_CACHE", "CLIPFLOW_MEMORY",
        "CLIPFLOW_LIBRARY_DIR", "CLIPFLOW_CACHE_DIR", "CLIPFLOW_MODELS_DIR",
    }


def test_a_saved_model_folder_counts_in_the_running_player_without_a_restart(tmp_path, monkeypatch):
    from clipflow.setup import weights as weights_setup

    _isolate_settings(tmp_path, monkeypatch)
    monkeypatch.setattr(settings, "_installed", lambda module: True)  # Only the model folder matters here.
    settings.save("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))  # Its default bandit folder stays empty.
    kept = tmp_path / "old-models/bandit"
    kept.mkdir(parents=True)
    (kept / weights_setup.FILES["bandit"][2]).write_bytes(b"w" * weights_setup.FILES["bandit"][4])
    settings.save("CLIPFLOW_BANDIT_DIR", str(kept))
    rows = settings.describe()
    assert next(f for f in settings.features(rows) if f["id"] == "dialogue")["state"] == "ready"
    settings.save("CLIPFLOW_BANDIT_DIR", "")  # Cleared: the default folder is used again.
    assert weights_setup.target("bandit").parent == tmp_path / "data/models/bandit"


def test_versions_keep_their_notes_when_the_folder_is_copied(tmp_path):
    import shutil

    from clipflow.live.edits.identity import revision_key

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
    feedback.add(folder, first, "Keep this", 0, 0, 0, 0, {})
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


def test_agent_names_an_edit_through_the_workflow_tool(movie, tmp_path):
    ws = Workspace(tmp_path)
    folder = tmp_path / "output/live"
    publish(movie, folder, why=WHY)
    before = list(revisions(folder))
    workflow(ws, dict(op="announce", title="Not Yet", phrase="Catch that\nblade"))
    session = json.loads((folder / ".session.json").read_text(encoding="utf8"))
    assert (session["title"], session["phrase"], session["previous"]) == ("Not Yet", "Catch that blade", before)
    workflow(ws, dict(op="announce", phrase="Sharper now"))
    revised = json.loads((folder / ".session.json").read_text(encoding="utf8"))
    assert (revised["title"], revised["phrase"], revised["started"]) == ("Not Yet", "Sharper now", session["started"])
    with pytest.raises(ValueError, match="title, a phrase or both"):
        workflow(ws, dict(op="announce"))


def test_a_new_edit_opens_the_player_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from clipflow.live import presence

    ws, started, running = Workspace(tmp_path), [], SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(live, "_opened", {})
    monkeypatch.setattr(live, "_offered", set())
    monkeypatch.setattr(live, "_screen", lambda env: env)
    monkeypatch.setattr(live, "find_spec", lambda name: object())
    monkeypatch.setattr(live.processes, "popen", lambda command, **o: started.append((command, o)) or running)
    workflow(ws, dict(op="announce", title="Switched off"))
    assert not started
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", "from-the-file")
    monkeypatch.setattr(live.settings, "_applied", {"CLIPFLOW_LIBRARY_DIR"})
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

    monkeypatch.setattr(live.processes, "popen", refuse)
    workflow(ws, dict(op="announce", title="Without a window"))
    assert json.loads((tmp_path / "output/live/.session.json").read_text(encoding="utf8"))["title"] == "Without a window"


def test_a_linux_player_finds_the_desktop_the_agent_did_not_pass_on(tmp_path):
    from clipflow.agent.live_command import _screen

    assert _screen({"DISPLAY": ":5"}) == {"DISPLAY": ":5"}
    (tmp_path / "wayland-0").touch()
    env = {"XDG_RUNTIME_DIR": str(tmp_path)}
    assert _screen(env) == {**env, "WAYLAND_DISPLAY": "wayland-0"}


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


def test_project_listing_scans_once_and_decodes_only_a_requested_version(movie, tmp_path, monkeypatch):
    from clipflow.live.edits import identity

    folder = tmp_path / "output/live"
    publish(movie, folder, why="The first cut of the whole clip.")
    ui = ReviewSession(folder, tmp_path / "cache", base=tmp_path)
    scans = []
    identify = identity.identify

    def observe(path, files):
        scans.append(path)
        return identify(path, files)

    monkeypatch.setattr(identity, "identify", observe)
    row, = ui.execute(dict(action="projects"))["projects"]
    assert scans == [folder] and not (ui.tmp / "thumbs").exists()
    request = dict(action="project_preview", path=row["live"], session=row["session"], latest=row["latest"])
    assert ui.execute(dict(request, latest=str(movie))) is None
    assert ui.execute(dict(request, path=str(tmp_path))) is None
    assert Path(ui.execute(request)).is_file()
    assert scans == [folder]


def test_first_project_selection_probes_video_without_a_console(movie, tmp_path, monkeypatch):
    from clipflow.core import processes

    folder = tmp_path / "output/live"
    publish(movie, folder, why="The first cut of the whole clip.")
    ui = ReviewSession(folder, tmp_path / "cache", base=tmp_path)
    row, = ui.execute(dict(action="projects"))["projects"]
    run = subprocess.run
    flags = []

    def observe(command, **options):
        if processes.program_name(command) == "ffprobe":
            flags.append(options.get("creationflags", 0))
        return run(command, **options)

    monkeypatch.setattr(subprocess, "run", observe)
    details = ui.execute(dict(action="project_details", path=row["live"], session=row["session"]))
    assert details["video"]["width"] == 160
    assert flags == [getattr(subprocess, "CREATE_NO_WINDOW", 0)]


def test_project_details_tell_the_last_change_and_the_newest_answered_notes(movie, tmp_path):
    folder = tmp_path / "output/live"
    first = publish(movie, folder, why="The first cut of the whole clip.")
    publish(movie, folder, why="A longer hold on the last frame.")
    revision = next(key for key, path in session_files(folder).items() if path == first)
    for number in range(5):
        key = feedback.add(folder, revision, f"Note {number}", number, number + 1, 0, 1, {})
        if number:
            feedback.update(folder, key, 1, "addressed", f"Fixed {number}")
    ui = ReviewSession(folder, tmp_path / "cache", base=tmp_path)
    with pytest.raises(KeyError):  # Only a listed project can be read.
        ui.execute(dict(action="project_details", path=str(folder), session=None))
    row, = ui.execute(dict(action="projects"))["projects"]
    found = ui.execute(dict(action="project_details", path=row["live"], session=row["session"]))
    assert found["version"] == 1 and found["why"] == "A longer hold on the last frame."
    assert found["video"]["width"] > 0 and found["video"]["fps"] > 0 and found["video"]["seconds"] > 0
    assert [note["text"] for note in found["notes"]] == ["Note 4", "Note 3", "Note 2"]
    assert found["notes"][0] == dict(version=0, frame=4, end_frame=5, text="Note 4", reply="Fixed 4")
