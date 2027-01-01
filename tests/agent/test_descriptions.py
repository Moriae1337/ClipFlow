import os

import pytest

from clipflow.agent import antigravity
from clipflow.agent.mcp.workflow import workflow
from clipflow.core.workspace import Workspace
from clipflow.live.edits.versions import publish, session_files
from clipflow.live.review import descriptions as live_descriptions
from tests.helpers.evidence import minimal_mp4


def test_publish_needs_a_real_description_before_it_copies_anything(tmp_path):
    source = tmp_path / "cut.mp4"
    source.write_bytes(minimal_mp4(b"one"))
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


@pytest.mark.parametrize("project", ("output/blind", "output/work/blind"))
def test_the_stop_hook_asks_once_per_turn_for_versions_published_without_a_description(tmp_path, project):
    workspace = Workspace(tmp_path)
    event = dict(op="event", session_id="s", turn_id="t")
    folder = tmp_path / project / "output/live"
    old = folder / "old.mp4"
    folder.mkdir(parents=True)
    old.write_bytes(minimal_mp4(b"old"))
    os.utime(old, (1, 1))  # Published before the turn: not this turn's business.
    assert workflow(workspace, dict(event, event="UserPromptSubmit")) == {}
    assert workflow(workspace, dict(event, event="Stop")) == {}  # Nothing new yet.

    workflow(workspace, dict(event, turn_id="u", event="UserPromptSubmit"))
    fresh = folder / "fresh.mp4"
    fresh.write_bytes(minimal_mp4(b"new"))
    said = workflow(workspace, dict(event, turn_id="u", event="Stop"))
    assert said["decision"] == "block" and f"{project}/output/live/fresh.mp4" in said["reason"]
    assert "old.mp4" not in said["reason"] and "op=publish" in said["reason"]
    assert workflow(workspace, dict(event, turn_id="u", event="Stop")) == {}  # Asked once per turn.

    workflow(workspace, dict(event, turn_id="v", event="UserPromptSubmit"))
    other = folder / "described.mp4"
    other.write_bytes(minimal_mp4(b"described"))
    live_descriptions.describe(other, "Added rain at 3.0s to carry the mood.")
    assert workflow(workspace, dict(event, turn_id="v", event="Stop")) == {}
    assert len(session_files(folder)) == 3


def test_a_broken_turn_file_never_fails_the_hook(tmp_path):
    (tmp_path / "output/mcp").mkdir(parents=True)
    (tmp_path / "output/mcp/live-turns.json").write_text("{broken", encoding="utf8")
    event = dict(op="event", session_id="s", turn_id="t")
    assert workflow(Workspace(tmp_path), dict(event, event="Stop")) == {}


def test_antigravity_only_continues_a_normal_top_level_stop_once(tmp_path):
    start = dict(hookEventName="PreInvocation", invocationNum=0, conversationId="private-id")
    stop = dict(hookEventName="Stop", conversationId="private-id", terminationReason="NO_TOOL_CALL", fullyIdle=True)
    assert antigravity.handle(tmp_path, dict(start, rootConversationId="parent")) == {}
    assert not (tmp_path / "output").exists()
    assert antigravity.handle(tmp_path, start) == {}
    assert "private-id" not in (tmp_path / "output/mcp/live-turns.json").read_text()
    fresh = tmp_path / "output/live/fresh.mp4"
    fresh.parent.mkdir()
    fresh.write_bytes(minimal_mp4(b"new"))
    for event in (dict(start, invocationNum=1), dict(stop, continuationActive=True), dict(stop, fullyIdle=False),
                  dict(stop, terminationReason="USER_CANCELED"), dict(stop, executionNum=1)):
        assert antigravity.handle(tmp_path, event) == {}
    result = antigravity.handle(tmp_path, stop)
    assert result["decision"] == "continue" and "fresh.mp4" in result["reason"]
    assert antigravity.handle(tmp_path, stop) == {}
