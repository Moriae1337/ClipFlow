"""Exercise the Codex lifecycle contract without trusting hooks or calling a model."""

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.application.mcp import edit_workflow, review_memory
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

CONFIG = Path(__file__).resolve().parents[3] / ".codex" / "hooks.json"


def client(path):
    return create_compact_server(SimpleNamespace(workspace=Workspace(path)))


def call(server, action="workflow", **options):
    reply = asyncio.run(server.call_tool("review_edit", dict(action=action, options=options)))
    return json.loads(reply[0].text)


def event(server, name="Stop", session="session", turn="turn", active=False):
    config = json.loads(CONFIG.read_text(encoding="utf8"))["hooks"]
    handler = config[name][0]["hooks"][0]
    assert (handler["server"], handler["tool"], handler["type"]) == ("clipflow", "review_edit", "mcp_tool")
    assert handler["timeout"] <= 3
    values = {"session_id": session, "turn_id": turn, "stop_hook_active": active}
    args = handler["input"]
    for k, v in args["options"].items():
        if v.startswith("${"):
            args["options"][k] = values[v[2:-1]]
    return call(server, args["action"], **args["options"])


def key(server, **scope):
    context = event(server, "UserPromptSubmit", **scope)["hookSpecificOutput"]
    assert context["hookEventName"] == "UserPromptSubmit"
    return re.search(r"[a-f0-9]{32}", context["additionalContext"])[0]


@pytest.fixture
def draft(tmp_path):
    (tmp_path / "base.mp4").write_bytes(b"base")
    (tmp_path / "v1.mp4").write_bytes(b"v1")
    server = client(tmp_path)
    return server, key(server)


def test_idle_project_and_other_turns_never_continue(draft, tmp_path):
    server, run = draft
    assert event(server) == {}
    assert not (tmp_path / "output").exists()
    state = call(server, op="start", run=run, baseline="base.mp4")
    assert state["stage"] == "story" and state["remaining"][-1] == "review"
    assert event(server, turn="elsewhere") == {}
    assert event(server, session="other") == {}
    assert event(server, active=True) == {}
    assert event(server)["decision"] == "block"
    assert event(server) == {}
    assert event(server, active=True) == {}
    assert call(server, op="status", run=run)["status"] == "paused"


def test_progress_budget_interrupt_and_resume(draft, tmp_path):
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4", passes=["story", "audio"])
    first = event(server)
    assert run in first["reason"] and "story" in first["reason"]
    server = client(tmp_path)
    stage = call(server, op="advance", run=run, stage="story", outcome="keep", observation="Untrusted note")
    assert stage["stage"] == "audio"
    second = event(server, active=True)
    assert "audio" in second["reason"] and "Untrusted note" not in second["reason"]
    stage = call(server, op="advance", run=run, stage="audio", outcome="rendered",
                 render="v1.mp4", observation="Line intact")
    assert stage["baseline"] == "v1.mp4" and stage["stage"] == "review"
    assert event(server, active=True) == {}
    assert call(server, op="status", run=run)["status"] == "paused"
    assert call(server, op="resume", run=run)["continuations"] == 2
    done = call(server, op="advance", run=run, stage="review", observation="Checked playback", outcome="verified")
    assert done["status"] == "complete" and done["next"] is None
    assert event(server, active=True) == {}
    with pytest.raises(ToolError, match="already started"):
        call(server, op="start", run=run, baseline="base.mp4")


@pytest.mark.parametrize("reason", ["Interrupt", "pause", "blocked"])
def test_pause_stops_continuations(draft, reason):
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4", passes=["transitions"])
    if reason == "Interrupt":
        assert event(server, reason) == {}
    elif reason == "pause":
        call(server, op="pause", run=run)
    else:
        call(server, op="advance", run=run, stage="transitions", outcome="blocked", observation="Need timing lock")
    assert event(server) == {}
    assert call(server, op="status", run=run)["status"] == "paused"


def trial(server, candidate, decision):
    t = call(server, "compare", baseline="base.mp4", candidate=candidate,
             focus="turn", intent="Keep eyes sharp", timestamps=[0.125, 0.25])
    call(server, "record", comparison=t["comparison"], choice=decision, observation="Frame check",
         **({"next_change": "Move blur"} if decision == "retry" else {}))
    return t["comparison"]


@pytest.mark.parametrize("choice", ["tie", "baseline", "candidate", "retry"])
def test_workflow_uses_recorded_trial_and_limits_retries(draft, monkeypatch, tmp_path, choice):
    server, run = draft
    monkeypatch.setattr(review_memory, "inspect_frames", lambda path, times: dict(
        sheets=[b"frame"], frame_indices=[3, 6], sampled_times=times))
    call(server, op="start", run=run, baseline="base.mp4", passes=["transitions"])
    advance = dict(op="advance", run=run, stage="transitions", outcome="compared", observation="Checked turn")
    with pytest.raises(ToolError, match="Record a comparison"):
        call(server, **advance, comparison="1"*64)
    token = trial(server, "v1.mp4", choice)
    result = call(server, **advance, comparison=token)
    assert result["baseline"] == ("v1.mp4" if choice == "candidate" else "base.mp4")
    if choice != "retry":
        assert result["stage"] == "review"
        return
    assert result["stage"] == "transitions"
    assert result["history"][-1]["decision"]["next_change"] == "Move blur"
    with pytest.raises(ToolError, match="already used"):
        call(server, **advance, comparison=token)
    (tmp_path / "v2.mp4").write_bytes(b"v2")
    paused = call(server, **advance, comparison=trial(server, "v2.mp4", "retry"))
    assert paused["status"] == "paused" and event(server) == {}


def test_scope_and_baseline_validation(draft, tmp_path):
    server, run = draft
    with pytest.raises(ToolError):
        call(server, op="start", run=run, baseline="../outside.mp4")
    with pytest.raises(ToolError):
        call(server, op="start", run=run, baseline="base.mp4", passes=["review", "color"])
    call(server, op="start", run=run, baseline="base.mp4", passes=["color"])
    with pytest.raises(ToolError, match="current pass"):
        call(server, op="advance", run=run, stage="review", observation="Skipped", outcome="verified")
    with pytest.raises(ToolError, match="compare and record"):
        call(server, op="advance", run=run, stage="color", observation="New", outcome="rendered", render="v1.mp4")
    (tmp_path / "base.mp4").write_bytes(b"replaced")
    with pytest.raises(ToolError, match="Baseline changed"):
        call(server, op="advance", run=run, stage="color", observation="Fine", outcome="keep")


def test_simultaneous_stop_only_continues_once(draft, tmp_path):
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4")
    options = dict(op="event", event="Stop", session_id="session", turn_id="turn", stop_hook_active=False)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: edit_workflow.workflow(Workspace(tmp_path), options), range(3)))
    assert sum(r.get("decision") == "block" for r in results) == 1


def test_discovery_and_compact_contract(draft):
    server, _ = draft
    assert len(asyncio.run(server.list_tools())) == 14
    result = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit"}))
    assert "workflow" in json.loads(result[0].text)["actions"]
    schema = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit", "action": "workflow"}))
    assert set(json.loads(schema[0].text)["options"]["discriminator"]["mapping"]) == {
        "start", "status", "pause", "resume", "advance", "event"
    }
    with pytest.raises(ToolError):
        call(server, op="event", event="UserPromptSubmit", session_id="a", turn_id="b", prompt="private text")


def test_stale_trial_cannot_be_promoted(tmp_path, draft, monkeypatch):
    server, run = draft
    monkeypatch.setattr(review_memory, "inspect_frames", lambda path, times: dict(
        sheets=[b"frame"], frame_indices=[3, 6], sampled_times=times))
    call(server, op="start", run=run, baseline="base.mp4", passes=["color"])
    token = trial(server, "v1.mp4", "candidate")
    (tmp_path / "v1.mp4").write_bytes(b"new edit")
    with pytest.raises(ToolError, match="Candidate changed"):
        call(server, op="advance", run=run, stage="color", comparison=token,
             outcome="compared", observation="Old verdict")
    state = call(server, op="status", run=run)
    assert state["baseline"] == "base.mp4" and state["history"] == []


def test_new_turn_explicitly_resumes_the_same_edit_once(draft, tmp_path):
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4", passes=["audio", "transitions"])
    assert event(server)["decision"] == "block"
    call(server, op="advance", run=run, stage="audio", outcome="rendered",
         observation="Voice and ambience checked", render="v1.mp4")
    event(server, "Interrupt")
    server = client(tmp_path)
    next_run = key(server, turn="next")
    assert event(server, turn="next") == {}
    with pytest.raises(ToolError, match="same Codex session"):
        call(server, op="resume", run=key(server, session="different"), previous_run=run)
    state = call(server, op="resume", run=next_run, previous_run=run)
    assert state["remaining"] == ["transitions", "review"]
    assert state["history"][0]["observation"] == "Voice and ambience checked"
    assert state["continuations"] == 1 and state["baseline"] == "v1.mp4"
    assert event(server, active=True) == {}
    assert event(server, turn="next")["decision"] == "block"
    assert call(server, op="status", run=next_run)["continuations"] == 2
    with pytest.raises(ToolError, match="Only a paused"):
        call(server, op="resume", run=key(server, turn="third"), previous_run=run)


def test_resume_keeps_stale_or_conflicting_runs_untouched(draft, tmp_path):
    server, run = draft
    target = key(server, turn="new")
    for current in (run, target):
        call(server, op="start", run=current, baseline="base.mp4")
    with pytest.raises(ToolError, match="Only a paused"):
        call(server, op="resume", run=run)
    call(server, op="pause", run=run)
    with pytest.raises(ToolError, match="unused"):
        call(server, op="resume", run=target, previous_run=run)
    (tmp_path / "base.mp4").write_bytes(b"changed")
    with pytest.raises(ToolError, match="Baseline changed"):
        call(server, op="resume", run=key(server, turn="third"), previous_run=run)
    assert call(server, op="status", run=run)["status"] == "paused"
    assert call(server, op="status", run=target)["status"] == "active"
