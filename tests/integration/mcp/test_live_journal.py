"""The journal keeps what the agent did, with or without an open player."""

import asyncio
import json
import time

import pytest

pytest.importorskip("mcp")

from clipflow.agent.mcp.live_events import Observation, observe
from clipflow.core.workspace import Workspace
from clipflow.live.edits.identity import revision_key
from clipflow.live.review import journal


def _live(root):
    folder = root / "output/live"
    folder.mkdir(parents=True)
    return folder


def _call(root, name, result=None, error=None, **arguments):
    async def invoke(name, arguments):
        if error:
            raise error
        return result if result is not None else {"state": "done"}

    return asyncio.run(observe(Workspace(root), invoke, name, arguments))


def test_calls_are_kept_in_plain_words_without_a_player(tmp_path):
    folder = _live(tmp_path)
    _call(tmp_path, "prepare_audio", action="lines", options=dict(video="media/fight.mp4", start=4, end=6.5))
    _call(tmp_path, "prepare_audio", action="search", options=dict(query="metal impact"))
    for _ in range(3):
        _call(tmp_path, "review_edit", action="workflow", options=dict(op="feedback"))
    _call(tmp_path, "review_edit", action="workflow", options=dict(op="feedback", id="a", reply="Made it darker."))
    with pytest.raises(ValueError):
        _call(tmp_path, "edit_visuals", action="render", options=dict(plan="project.json"),
              error=ValueError("Error executing tool edit_visuals: Missing\nsource.mp4"))
    _call(tmp_path, "prepare_audio", {"state": "failed", "error": "No voice"}, options=dict(plan={"private": "text"}))
    rows = journal.entries(folder)
    assert [(row["text"], row["count"], row["phase"], row["note"]) for row in rows] == [
        ("Searched the spoken lines \u00b7 fight.mp4 \u00b7 4.00\u20136.50 s", 1, "done", ""),
        ("Searched for sounds \u00b7 \u201cmetal impact\u201d", 1, "done", ""),
        ("Checked for your notes", 3, "done", ""),
        ("Replied to your note", 1, "done", "Made it darker."),
        ("Rendered a speed change \u00b7 project.json", 1, "failed", "Missing source.mp4"),
        ("Separated voice from background", 1, "failed", "No voice"),
    ]
    assert b"private" not in (folder / journal.DB).read_bytes()


def test_searches_keep_what_they_found_and_what_the_next_version_used(tmp_path):
    folder = _live(tmp_path)
    _call(tmp_path, "edit_visuals", {"items": [{"id": "camera_shake"}, {"id": "zoom_blur"}]}, action="catalog",
          options=dict(intent="sharp impact"))
    sound = "shared:sfx/cc0/Water Splash__320263.wav"
    _call(tmp_path, "prepare_audio", {"results": [{"path": sound, "title": "Water Splash__320263"}]},
          action="search", options=dict(query="splash"))
    _call(tmp_path, "prepare_audio", action="lines", options=dict(video="media/fight.mp4", start=0, end=1))
    video = folder / "v1.mp4"
    video.write_bytes(b"\0\0\0\x08ftyp\0\0\0\x08moov\0\0\0\x08mdat")
    (folder / f".plan-{revision_key(video)}.json").write_text(json.dumps(
        dict(edit={}, effects=[dict(kind="camera_shake")], audio=dict(path=sound))))
    looks, sounds, _, version = journal.entries(folder)
    assert looks["text"] == "Searched for effects \u00b7 \u201csharp impact\u201d" and looks["tab"] == "visual"
    assert looks["found"] == [dict(title="camera shake", key="camera_shake", used=True),
                              dict(title="zoom blur", key="zoom_blur", used=False)]
    assert sounds["found"] == [dict(title="Water Splash", key=sound, used=True)] and sounds["tab"] == "audio"
    assert version["kind"] == "version" and journal.files(folder) == ["media/fight.mp4"]


def test_a_call_goes_to_the_project_its_files_lie_in(tmp_path):
    root, project = _live(tmp_path), _live(tmp_path / "output/duel")
    _call(tmp_path, "edit_visuals", action="render", plan="output/duel/work/a.json")
    _call(tmp_path, "review_edit", action="workflow", options=dict(op="feedback", live_project="output/duel"))
    _call(tmp_path, "edit_visuals", action="render", plan="../elsewhere/a.json")
    assert [row["text"] for row in journal.entries(project)] == [
        "Rendered a speed change \u00b7 a.json", "Checked for your notes",
    ]
    assert len(journal.entries(root)) == 1


def test_background_results_and_session_boundaries(tmp_path):
    folder = _live(tmp_path)
    job = Observation(Workspace(tmp_path), "edit_visuals", dict(action="render", plan="cut.json"))
    job.send("started")
    assert journal.entries(folder)[-1]["phase"] == "working"
    job.send("done", {"state": "done"}, background=True)
    job.send("done", {"state": "rendering"})  # The first answer can arrive after the job has ended.
    assert [row["phase"] for row in journal.entries(folder)] == ["done"]
    lost = Observation(Workspace(tmp_path), "edit_visuals", {"action": "render"})
    lost.started -= journal.STALE_SECONDS + 1
    lost.send("started")
    assert "unfinished" in {row["phase"] for row in journal.entries(folder)}
    (folder / ".session.json").write_text(json.dumps(dict(started=time.time(), title="Next", previous=[])))
    assert journal.entries(folder) == []
    _call(tmp_path, "edit_visuals", action="render", video="v.mp4")
    assert [row["text"] for row in journal.entries(folder)] == ["Rendered a speed change \u00b7 v.mp4"]


def test_many_calls_at_once_are_all_kept_and_every_action_has_words(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from clipflow.agent.mcp.live_events import _DEFAULT
    from clipflow.agent.mcp.routes import ACTIONS

    folder, workspace = _live(tmp_path), Workspace(tmp_path)

    def one(number):
        item = Observation(workspace, "edit_visuals", dict(action="render", plan=f"{number}.json"))
        item.send("started")
        item.send("done", {"state": "done"})

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(100)))  # Far past the 64 events the status file holds.
    rows = journal.entries(folder)
    assert len(rows) == 100 and {row["phase"] for row in rows} == {"done"}
    for tool in ACTIONS.keys() | _DEFAULT.keys():
        for action in {*ACTIONS.get(tool, ()), *filter(None, [_DEFAULT.get(tool)])}:
            assert action in journal.WORDS[tool], (tool, action)
