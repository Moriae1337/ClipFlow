"""Exercise local preview publication, isolation and seeking."""

import json
import threading
from http.client import HTTPConnection
from types import SimpleNamespace

import pytest

from clipflow.application import live_activity
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.cli import main
from clipflow.interfaces.commands import live
from clipflow.interfaces.commands.live import Player, publish, revisions


def box(kind, payload):
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


# Only the container boundaries matter for these transport tests.
MP4 = box(b"ftyp", b"isom") + box(b"moov", b"header") + box(b"mdat", b"frame data")


def test_windows_player_default_and_browser_opt_in(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(live.sys, "platform", "win32")
    monkeypatch.setattr(live, "_desktop", lambda path: calls.append(path) or 0)
    monkeypatch.setattr(live.Player, "serve_forever", lambda self: calls.append("server"))
    monkeypatch.setattr(live.webbrowser, "open", lambda url: calls.append("open"))
    args = ["live", "--port", "0", "--folder", str(tmp_path)]
    assert main(args) == main([*args, "--browser"]) == main([*args, "--no-open"]) == 0
    assert calls == [tmp_path, "open", "server", "server"]


def test_native_playlist_preserves_order_and_unicode(tmp_path):
    playlist = tmp_path / "versions.json"
    live._write_playlist(playlist, {})
    assert json.loads(playlist.read_text()) == []
    files = {"v1": tmp_path / "First draft.mp4", "v2": tmp_path / "Final \u2605-tmp01234567.mp4"}
    for source in files.values():
        source.write_bytes(MP4)
    live._write_playlist(playlist, files)
    entries = json.loads(playlist.read_text())
    assert [entry["id"] for entry in entries] == list(files)
    assert [entry["name"] for entry in entries] == ["First draft", "Final \u2605"]
    assert [entry["path"] for entry in entries] == list(map(str, files.values()))
    assert not playlist.with_suffix(".tmp").exists()


@pytest.fixture
def request_player(tmp_path):
    with Player(tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()

        def fetch(path, method="GET", **headers):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path, headers=headers)
                response = connection.getresponse()
                return response.status, response.headers, response.read()
            finally:
                connection.close()

        try:
            yield fetch
        finally:
            server.shutdown()
            thread.join()


def test_live_revisions_are_snapshots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "draft.mp4"
    folder = tmp_path / "output/live"
    source.write_bytes(MP4)
    assert main(["live", "--publish", str(source)]) == 0
    first = revisions(folder)
    assert len(first) == 1
    source.write_bytes(MP4[:-1])
    assert main(["live", "--publish", str(source)]) == 1
    assert revisions(folder) == first
    assert not list(folder.glob("*.part"))
    source.write_bytes(MP4 + box(b"free", b"extra"))
    second = publish(source, folder)
    assert second.read_bytes() == source.read_bytes()
    assert next(iter(first.values())).read_bytes() == MP4
    assert len(revisions(folder)) == 2


def test_agent_marker_is_bound_to_one_snapshot(tmp_path):
    folder = tmp_path / "output/live"
    source = tmp_path / "draft.mp4"
    source.write_bytes(MP4)
    args = ["live", "--folder", str(folder), "--at", "3.25", "--note", "Hold this frame"]
    first = publish(source, folder)
    assert main([*args, "--point", "0.45", "0.6"]) == 0
    marker = folder / f".agent-{live_activity.revision_key(first)}.json"
    cue = json.loads(marker.read_text())
    assert cue["point"] == [0.45, 0.6] and cue["seconds"] == 3.25
    assert main([*args, "--point", "1.1", "0"]) == 1
    assert json.loads(marker.read_text()) == cue
    second = publish(source, folder)
    response = [
        SimpleNamespace(type="text", text='{"sampled_times":[1,2,4.25]}'),
        SimpleNamespace(type="image", data="data"),
    ]
    workspace = Workspace(tmp_path)
    live_activity.report(workspace, "frames", {"video": source.name}, response)
    other = folder / f".agent-{live_activity.revision_key(second)}.json"
    observed = json.loads(other.read_text())
    assert observed["action"] == "review_edit.frames" and observed["seconds"] == 4.25
    assert json.loads(marker.read_text()) == cue
    source.write_bytes(MP4 + box(b"free", b"changed"))
    live_activity.report(workspace, "frames", {"video": source.name}, response)
    assert json.loads(other.read_text()) == observed
    live_activity.report(
        workspace,
        "compare",
        {"baseline": str(second), "focus": "Eye", "intent": "Keep detail"},
        {"sampled_times": [2, 3]},
    )
    assert json.loads(other.read_text())["note"] == "Eye - Keep detail"


def test_live_marker_burst_is_ordered_and_bounded(tmp_path, monkeypatch):
    clock = SimpleNamespace(time=lambda: 100.0)
    monkeypatch.setattr(live_activity, "time", clock)
    key = "a" * 64
    marker = tmp_path / f".agent-{key}.json"
    for second in range(35):
        live_activity.mark(tmp_path, key, second, "edit", "")
    latest = json.loads(marker.read_text())
    events = [*latest["recent"], latest]
    assert [cue["seconds"] for cue in events] == list(range(3, 35))
    assert all(a["updated"] < b["updated"] for a, b in zip(events, events[1:]))
    clock.time = lambda: 106.0
    live_activity.mark(tmp_path, key, 2, "edit", "")
    assert json.loads(marker.read_text())["recent"] == []


def test_live_session_waits_for_new_preview(tmp_path, monkeypatch):
    folder = tmp_path / "live"
    source = tmp_path / "draft.mp4"
    source.write_bytes(MP4)
    publish(source, folder)
    args = ["live", "--folder", str(folder)]
    monkeypatch.setattr(live.sys, "platform", "win32")
    monkeypatch.setattr(live, "_desktop", lambda folder: 0)
    assert main([*args, "--begin", "First cut"]) == 0
    assert main([*args, "--at", "1"]) == 1
    assert main([*args, "--status", "Checking dialogue"]) == 0
    assert json.loads((folder / ".session.json").read_text())["message"] == "Checking dialogue"
    new = publish(source, folder)
    assert list(live._session_files(folder).values()) == [new]
    assert main([*args, "--at", "1"]) == 0


def test_live_only_lists_finished_local_files(request_player, tmp_path):
    fetch = request_player
    assert b"Play from start" in fetch("/")[2]
    (tmp_path / "private.txt").write_bytes(MP4)
    (tmp_path / "draft.part").write_bytes(MP4)
    (tmp_path / ".temp.mp4").write_bytes(MP4)
    draft = tmp_path / "draft.mp4"
    draft.write_bytes(MP4[:-1])
    assert json.loads(fetch("/versions")[2]) == []
    draft.write_bytes(MP4)
    (item,) = json.loads(fetch("/versions")[2])
    assert item["name"] == "draft"
    assert fetch(item["url"])[2] == MP4
    assert fetch("/versions", Host="example.org")[0] == 403
    assert fetch("/private.txt")[0] == 404
    assert fetch("/media/../draft.mp4")[0] == 404
    draft.write_bytes(MP4 + box(b"free", b"x"))
    assert fetch(item["url"])[0] == 404
    assert json.loads(fetch("/versions")[2])[0]["url"] != item["url"]


@pytest.mark.parametrize(
    "query,left,right",
    [("0-3", 0, 4), ("8-", 8, len(MP4)), ("-5", len(MP4) - 5, len(MP4)), ("2-999", 2, len(MP4))],
)
def test_live_seeking(request_player, tmp_path, query, left, right):
    (tmp_path / "clip.mp4").write_bytes(MP4)
    url = json.loads(request_player("/versions")[2])[0]["url"]
    status, headers, body = request_player(url, Range="bytes=" + query)
    assert status == 206 and body == MP4[left:right]
    assert headers["Content-Range"] == f"bytes {left}-{right - 1}/{len(MP4)}"
    assert headers["Content-Length"] == str(right - left)
    assert request_player(url, "HEAD")[2] == b""
    assert request_player(url, Range="bytes=999-")[0] == 416
