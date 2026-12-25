import os

import pytest

from clipflow.live import descriptions as live_descriptions
from clipflow.live.versions import publish, session_files


def _mp4(tag: bytes) -> bytes:
    return b"\0\0\0\x08ftyp" + b"\0\0\0\x08moov" + (8 + len(tag)).to_bytes(4, "big") + b"mdat" + tag


def test_publish_needs_a_real_description_before_it_copies_anything(tmp_path):
    source = tmp_path / "cut.mp4"
    source.write_bytes(_mp4(b"one"))
    folder = tmp_path / "output/live"
    for why in (None, "", "fix", "   better    "):
        with pytest.raises(ValueError, match="Describe this version"):
            publish(source, folder, why=why)
    assert not folder.exists()
    video = publish(source, folder, why="Warmer   grade on faces at 2.0-4.5s so the eyes read.")
    assert live_descriptions.read(video) == "Warmer grade on faces at 2.0-4.5s so the eyes read."
    live_descriptions.describe(video, "Cooler grade at 2.0s after the note.")
    assert live_descriptions.read(video) == "Cooler grade at 2.0s after the note."
    with pytest.raises(ValueError, match="output/live"):
        live_descriptions.describe(source, "Not a published version at all.")


def test_the_stop_hook_asks_once_per_turn_for_versions_published_without_a_description(tmp_path):
    from clipflow.agent.edit_workflow import workflow
    from clipflow.core.workspace import Workspace

    workspace = Workspace(tmp_path)
    event = dict(op="event", session_id="s", turn_id="t")
    folder = tmp_path / "output/blind/output/live"
    old = folder / "old.mp4"
    folder.mkdir(parents=True)
    old.write_bytes(_mp4(b"old"))
    os.utime(old, (1, 1))  # Published before the turn: not this turn's business.
    assert workflow(workspace, dict(event, event="UserPromptSubmit"))["hookSpecificOutput"]
    assert workflow(workspace, dict(event, event="Stop")) == {}  # Nothing new yet.

    workflow(workspace, dict(event, turn_id="u", event="UserPromptSubmit"))
    fresh = folder / "fresh.mp4"
    fresh.write_bytes(_mp4(b"new"))
    said = workflow(workspace, dict(event, turn_id="u", event="Stop"))
    assert said["decision"] == "block" and "output/blind/output/live/fresh.mp4" in said["reason"]
    assert "old.mp4" not in said["reason"] and "op=publish" in said["reason"]
    assert workflow(workspace, dict(event, turn_id="u", event="Stop")) == {}  # Asked once per turn.

    workflow(workspace, dict(event, turn_id="v", event="UserPromptSubmit"))
    other = folder / "described.mp4"
    other.write_bytes(_mp4(b"described"))
    live_descriptions.describe(other, "Added rain at 3.0s to carry the mood.")
    assert workflow(workspace, dict(event, turn_id="v", event="Stop")) == {}
    assert len(session_files(folder)) == 3


def test_a_broken_turn_file_never_fails_the_hook(tmp_path):
    from clipflow.agent.edit_workflow import workflow
    from clipflow.core.workspace import Workspace

    (tmp_path / "output/mcp").mkdir(parents=True)
    (tmp_path / "output/mcp/live-turns.json").write_text("{broken", encoding="utf8")
    event = dict(op="event", session_id="s", turn_id="t")
    assert workflow(Workspace(tmp_path), dict(event, event="Stop")) == {}
