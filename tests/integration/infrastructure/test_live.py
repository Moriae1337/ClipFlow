"""Exercise local preview publication, isolation and seeking."""

import json
from types import SimpleNamespace

import pytest

from clipflow.agent import live_command as live
from clipflow.cli import main
from clipflow.core.workspace import Workspace
from clipflow.live import activity as live_activity
from clipflow.live.versions import publish, revisions


@pytest.mark.parametrize(
    "platform,launcher", [("darwin", "ClipFlowLive"), ("linux", "ClipFlow"), ("win32", "ClipFlowLive.exe")]
)
def test_packaged_agent_starts_the_desktop_launcher(tmp_path, monkeypatch, platform, launcher):
    folder = tmp_path / "output/live"
    (tmp_path / launcher).touch()
    started = []
    runtime = SimpleNamespace(frozen=True, platform=platform, executable=str(tmp_path / "agent"))
    monkeypatch.setattr(live, "sys", runtime)
    monkeypatch.setattr(live, "_opened", {})
    monkeypatch.setattr(live, "_offered", set())
    monkeypatch.setattr(live, "find_spec", lambda name: object())
    monkeypatch.setattr(live, "_screen", lambda env: {"DISPLAY": ":0"})
    monkeypatch.setattr(live.processes, "popen", lambda command, **options: started.append(command))
    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "1")
    assert live.open_for_edit(folder, tmp_path)
    assert started == [[str(tmp_path.resolve() / launcher), "live", "--folder", str(folder)]]


def box(kind, payload):
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


# Only the container boundaries matter for these transport tests.
MP4 = box(b"ftyp", b"isom") + box(b"moov", b"header") + box(b"mdat", b"frame data")


@pytest.mark.parametrize("rate,extra", [(22050, 17), (44100, 0), (48000, 509)])
def test_streaming_loudness_preserves_the_sample_grid(tmp_path, monkeypatch, rate, extra):
    import numpy as np

    from clipflow.live import soundtrack

    data = np.random.default_rng(12).standard_normal((2, 3 * rate + extra), dtype=np.float32)

    def blocks(path):
        for start in range(0, data.shape[1], 1024):
            yield data[:, start:start + 1024], rate

    monkeypatch.setattr(soundtrack, "decoded", blocks)
    sound = tmp_path / "rail.wav"
    sound.touch()
    power = np.square(data).mean(axis=0)
    edges = np.arange(0, power.size, soundtrack.STEP * rate).astype(int)
    levels = np.sqrt(np.add.reduceat(power, edges) / np.diff(np.append(edges, power.size)))
    np.testing.assert_allclose(soundtrack.loudness(sound), levels / levels.max(), rtol=1e-6)


def test_live_revisions_are_snapshots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "draft.mp4"
    folder = tmp_path / "output/live"
    source.write_bytes(MP4)
    assert main(["live", "--publish", str(source), "--why", "A test version for the Live replay."]) == 0
    first = revisions(folder)
    assert len(first) == 1
    source.write_bytes(MP4[:-1])
    assert main(["live", "--publish", str(source), "--why", "A test version for the Live replay."]) == 1
    assert revisions(folder) == first
    assert not list(folder.glob("*.part"))
    source.write_bytes(MP4 + box(b"free", b"extra"))
    second = publish(source, folder, why="A test version for the Live replay.")
    assert second.read_bytes() == source.read_bytes()
    assert next(iter(first.values())).read_bytes() == MP4
    assert len(revisions(folder)) == 2


def test_agent_marker_is_bound_to_one_snapshot(tmp_path):
    folder = tmp_path / "output/live"
    source = tmp_path / "draft.mp4"
    source.write_bytes(MP4)
    args = ["live", "--folder", str(folder), "--at", "3.25", "--note", "Hold this frame"]
    first = publish(source, folder, why="A test version for the Live replay.")
    assert main([*args, "--point", "0.45", "0.6"]) == 0
    marker = folder / f".agent-{live_activity.revision_key(first)}.json"
    cue = json.loads(marker.read_text())
    assert cue["point"] == [0.45, 0.6] and cue["seconds"] == 3.25
    assert main([*args, "--point", "1.1", "0"]) == 1
    assert json.loads(marker.read_text()) == cue
    second = publish(source, folder, why="A test version for the Live replay.")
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
    publish(source, folder, why="A test version for the Live replay.")
    args = ["live", "--folder", str(folder)]
    monkeypatch.setattr("clipflow.live.window.main.run", lambda folder, base=None: 0)
    assert main([*args, "--begin", "First cut"]) == 0
    assert main([*args, "--at", "1"]) == 1
    assert main([*args, "--status", "Checking dialogue"]) == 0
    assert json.loads((folder / ".session.json").read_text())["message"] == "Checking dialogue"
    assert main([*args, "--phrase", "Make every\ncut count."]) == 0
    session = json.loads((folder / ".session.json").read_text())
    assert (session["title"], session["message"], session["phrase"]) == (
        "First cut", "Checking dialogue", "Make every cut count.")
    assert main([*args, "--status", "Rendering"]) == 0
    assert json.loads((folder / ".session.json").read_text())["phrase"] == "Make every cut count."
    new = publish(source, folder, why="A test version for the Live replay.")
    assert list(live._session_files(folder).values()) == [new]
    assert main([*args, "--at", "1"]) == 0
    # The agent names a session while the player runs: no second window, no default task text.
    monkeypatch.setattr("clipflow.live.window.main.run", lambda folder, base=None: pytest.fail("opened a window"))
    assert main([*args, "--begin", "Second cut", "--phrase", "Let's make them rewind."]) == 0
    session = json.loads((folder / ".session.json").read_text())
    assert (session["title"], session["message"], session["phrase"]) == ("Second cut", "", "Let's make them rewind.")
