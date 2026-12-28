"""Exercise the Codex lifecycle contract without trusting hooks or calling a model."""

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.agent import edit_workflow, media_tools
from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.editing.review import review_memory

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

CONFIG = Path(__file__).resolve().parents[3] / ".codex" / "hooks.json"


@pytest.fixture(autouse=True)
def _sampled_frames(monkeypatch):
    """Answer frame requests without decoding: the drafts here are not real videos."""
    def sample(workspace, video, timestamps):
        return {"sheets": [b"sample"], "frame_indices": [round(t * 24) for t in timestamps]}

    # A context of its own, so a test's monkeypatch.undo() keeps it.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(media_tools, "inspect_frames", sample)
        yield
        # Undo a test's own replacement first, or it would put this one back for every later test.
        monkeypatch.undo()


def client(path):
    return create_server(SimpleNamespace(workspace=Workspace(path)))


def call(server, action="workflow", **options):
    reply = asyncio.run(server.call_tool("review_edit", dict(action=action, options=options)))
    return json.loads(reply[0].text)


def frames(server, video, **options):
    return call(server, "frames", video=video, timestamps=[0.125, 0.25], **options)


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
    assert state["remaining"] == ["refine", "review"]
    assert event(server, turn="elsewhere") == {}
    assert event(server, session="other") == {}
    assert event(server, active=True) == {}
    assert event(server)["decision"] == "block"
    assert event(server) == {}
    assert event(server, active=True) == {}
    assert call(server, op="status", run=run)["status"] == "paused"


def test_four_whole_cut_cycles_require_fresh_samples_and_keep_history(draft):
    server, run = draft
    state = call(server, op="start", run=run, baseline="base.mp4", iterations=4)
    refine = dict(op="advance", run=run, stage="refine", outcome="keep", observation="Preserve the pause")
    verify = dict(op="advance", run=run, stage="review", outcome="verified", observation="Pause still reads")
    for cycle in range(1, 5):
        assert state["iteration"] == cycle and state["remaining"] == ["refine", "review"]
        with pytest.raises(ToolError, match="frames"):
            call(server, **refine)
        frames(server, "base.mp4", run=run)
        call(server, **refine, critique="The contrast between the voices works.")
        if cycle == 1:
            with pytest.raises(ToolError, match="whole edit"):
                call(server, **verify, next_goal="Adjust rhythm", next_passes=["motion"])
        state = call(server, **verify, critique=f"Observation {cycle}")
        assert state["critique"] == f"Observation {cycle}"
    assert state["status"] == "complete" and len(state["history"]) == 8
    assert state["history"][0]["critique"] == "The contrast between the voices works."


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
    frames(server, "v1.mp4", run=run)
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


def test_whole_cut_selection_needs_new_evidence_and_can_restore(draft, monkeypatch):
    server, run = draft
    monkeypatch.setattr(review_memory, "inspect_frames", lambda path, times: dict(
        sheets=[b"frame"], frame_indices=[3, 6], sampled_times=times))
    call(server, op="start", run=run, baseline="base.mp4", iterations=2)
    frames(server, "base.mp4", run=run)
    call(server, op="advance", run=run, stage="refine", outcome="compared",
         comparison=trial(server, "v1.mp4", "candidate"), observation="Closer framing works")
    review = dict(op="advance", run=run, stage="review", observation="The reaction is too short")
    with pytest.raises(ToolError, match="frames"):
        call(server, **review, outcome="verified")
    frames(server, "v1.mp4", run=run)
    restored = call(server, **review, outcome="restore")
    assert restored["baseline"] == "base.mp4" and restored["iteration"] == 1
    frames(server, "base.mp4", run=run)
    again = call(server, **review, outcome="verified", next_goal="Keep the longer reaction")
    assert again["stage"] == "refine" and again["iteration"] == 2
    assert again["goal"] == "Keep the longer reaction" and not again["can_continue"]


@pytest.mark.parametrize("choice", ["retry"])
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


def render(server, tool="export_edit", action="timeline", **args):
    args.setdefault("options", {})
    reply = asyncio.run(server.call_tool(tool, dict(action=action, **args)))
    return json.loads(reply[0].text)


def respond(monkeypatch, **report):
    async def fake(self, group, action, options):
        assert "task_scope" not in options
        return report

    monkeypatch.setattr(RoutedActions, "call", fake)


def test_direct_export_arms_stop_and_follows_final_mix(draft, monkeypatch):
    server, run = draft
    respond(monkeypatch, video="base.mp4")
    first = render(server)["review_workflow"]
    assert (first["run"], first["stage"], first["baseline"]) == (run, "refine", "base.mp4")
    assert render(server)["review_workflow"] == first
    assert call(server, op="status", run=run)["remaining"] == ["refine", "review"]
    assert event(server)["decision"] == "block"
    respond(monkeypatch, output="v1.mp4")
    result = render(server, "mix_audio", "render", options={"video": "base.mp4"}, task_scope="targeted")
    assert result["review_workflow"]["baseline"] == "v1.mp4"
    assert call(server, op="status", run=run)["continuations"] == 1
    monkeypatch.undo()
    frames(server, "v1.mp4")
    call(server, op="advance", stage="refine", outcome="keep", observation="The new mix fits the action")
    call(server, op="advance", run=run, stage="review", outcome="verified", observation="Reviewed mix")
    respond(monkeypatch, output="v1.mp4")
    same = render(server, "mix_audio", "render", options={"video": "base.mp4"})
    assert same["review_workflow"]["status"] == "complete"
    respond(monkeypatch, video="base.mp4")
    assert render(server)["review_workflow"]["status"] == "active"
    assert event(server, active=True)["decision"] == "block"
    assert event(server, "Interrupt") == {}
    assert "review_workflow" not in render(server)


def test_frames_requested_with_the_render_count_as_its_review(draft, monkeypatch):
    from clipflow.source.scenes import motion_analysis

    server, run = draft
    original = RoutedActions.call

    async def export(self, group, action, options):
        if group != "export_edit":
            return await original(self, group, action, options)
        assert "check" not in options
        return dict(video="base.mp4")

    monkeypatch.setattr(RoutedActions, "call", export)
    monkeypatch.setattr(motion_analysis, "read_video_timing", lambda path: SimpleNamespace(duration=5, fps=24))
    refine = dict(op="advance", stage="refine", outcome="keep", observation="The pause reads")
    render(server)
    with pytest.raises(ToolError, match="frames"):
        call(server, **refine)
    assert render(server, options={"check": {"frames": [0.125, 0.25]}})["review_workflow"]["run"] == run
    assert call(server, op="status", run=run)["last_frame_indices"] == [3, 6]
    assert call(server, **refine)["stage"] == "review"


def test_review_requires_images_from_the_current_render(draft, monkeypatch):
    server, run = draft
    monkeypatch.setattr(edit_workflow.edit_defaults, "edit_cycles", lambda default: 0)
    verify = dict(op="advance", stage="review", run=run, outcome="verified", observation="Reviewed")
    with monkeypatch.context() as patch:
        respond(patch, video="base.mp4")
        render(server)
    with pytest.raises(ToolError, match="review_edit.frames"):
        call(server, **verify)
    frames(server, "v1.mp4")
    assert call(server, op="status", run=run)["last_frame_indices"] == []
    frames(server, "base.mp4")
    assert call(server, op="status", run=run)["last_frame_indices"] == [3, 6]
    with monkeypatch.context() as patch:
        respond(patch, video="v1.mp4")
        render(server)
    with pytest.raises(ToolError, match="review_edit.frames"):
        call(server, **verify)
    assert event(server)["decision"] == "block"
    frames(server, "v1.mp4")
    assert call(server, **verify)["status"] == "complete"


def test_frame_evidence_rejects_wrong_turn_and_missing_images(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").write_bytes(b"original")
    monkeypatch.setattr(media_tools, "inspect_frames", lambda *a: {"sheets": [], "frame_indices": [3, 6]})
    server = client(tmp_path)
    run = key(server)
    call(server, op="start", run=run, baseline="clip.mp4", passes=["review"])
    with pytest.raises(ToolError, match="current turn key"):
        frames(server, "clip.mp4", run="0" * 32)
    frames(server, "clip.mp4")
    assert call(server, op="status", run=run)["last_frame_indices"] == []
    assert call(server, op="advance", run=run, stage="review", observation="No image support",
                outcome="blocked")["status"] == "paused"


def test_changed_file_during_frame_review_does_not_count(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"original")

    def replace(workspace, video, timestamps):
        path.write_bytes(b"different file")
        return {"sheets": [b"sample"], "frame_indices": [3, 6]}

    monkeypatch.setattr(media_tools, "inspect_frames", replace)
    server = client(tmp_path)
    run = key(server)
    call(server, op="start", run=run, baseline="clip.mp4", passes=["review"])
    with pytest.raises(ToolError, match="changed while sampling"):
        frames(server, "clip.mp4")
    assert call(server, op="status", run=run)["last_frame_indices"] == []


def test_unhooked_and_targeted_renders_stay_idle(tmp_path, monkeypatch):
    server = client(tmp_path)
    respond(monkeypatch, video="base.mp4")
    for reply in (render(server, task_scope="targeted"), render(server, "compose_layers", "render")):
        assert reply["video"] == "base.mp4" and "live_error" in reply
        assert "review_workflow" not in reply and "library_offer" not in reply
    offer = render(server)["review_workflow"]
    assert offer["status"] == "available" and offer["baseline"] == "base.mp4" and "without run" in offer["next"]
    key(server)
    assert "review_workflow" not in render(server, task_scope="targeted")
    assert "review_workflow" not in render(server)
    assert event(server) == {}
    assert not review_memory.history_path(Workspace(tmp_path)).exists()


@pytest.mark.parametrize("tool,action", [
        ("compose_layers", "encode"),
        ("design_sound", "overlay"),
    ])
def test_finishing_operations_queue_the_video(draft, monkeypatch, tool, action):
    server, run = draft
    respond(monkeypatch, output="v1.mp4")
    if action == "encode":
        assert "review_workflow" not in render(server, tool, action, options={"transparent": True})
    if action == "overlay":
        assert "review_workflow" not in render(server, tool, action, options={"dry_run": True})
    assert render(server, tool, action)["review_workflow"]["run"] == run


def test_partial_renders_and_preflight_do_not_start_review(draft, monkeypatch):
    server, run = draft
    respond(monkeypatch, preview="base.mp4")
    assert "review_workflow" not in render(server, options={"preview": {"duration_frames": 3}})
    assert "review_workflow" not in render(server, "compose_layers", "preview")
    respond(monkeypatch, start=0, end=12, total=12)
    assert "review_workflow" not in render(server, action="project")
    respond(monkeypatch, output="base.mp4", start=1, end=12, total=12)
    assert "review_workflow" not in render(server, action="project", options={"render": True})
    assert "review_workflow" not in render(server, "mix_audio", "render", options={"plan": {}})
    assert event(server, turn="other") == {}
    respond(monkeypatch, output="base.mp4", start=0, end=12, total=12)
    assert render(server, action="project", options={"render": True})["review_workflow"]["run"] == run


def test_cut_poll_only_queues_a_finished_file(tmp_path):
    (tmp_path / "cut.mp4").write_bytes(b"draft")
    reports = iter([dict(state="rendering"), dict(state="failed"),
                    dict(state="done", preview="cut.mp4", look_final_args={"plan": "trial"})])
    jobs = SimpleNamespace(workspace=Workspace(tmp_path), apply_cut=lambda *a, **kw: next(reports))
    server = create_server(jobs)
    run = key(server)
    for _ in range(2):
        asyncio.run(server.call_tool("preview_edit", {"plan": "trial"}))
        assert not (tmp_path / "output").exists()
    report = json.loads(asyncio.run(server.call_tool("preview_edit", {"plan": "trial"}))[0].text)
    assert report["review_args"] == {"plan": "trial"}
    assert report["review_workflow"]["run"] == run


@pytest.mark.parametrize("hooked", [True, False])
def test_targeted_scope_survives_polling(tmp_path, hooked):
    reports = iter([dict(state="rendering"), dict(state="done", preview="cut.mp4")])
    jobs = SimpleNamespace(workspace=Workspace(tmp_path), apply_cut=lambda *a, **kw: next(reports))
    server = create_server(jobs)
    if hooked:
        key(server)
    else:
        call(server, op="announce", title="Targeted test")
    asyncio.run(server.call_tool("preview_edit", {"plan": "trial", "task_scope": "targeted"}))
    reply = asyncio.run(server.call_tool("preview_edit", {"plan": "trial"}))
    assert "review_workflow" not in json.loads(reply[0].text)
    assert event(server) == {}


def test_interrupted_render_cannot_arm_the_next_turn(draft, monkeypatch):
    server, run = draft

    async def interrupt(self, group, action, options):
        await server.call_tool("review_edit", dict(action="workflow", options=dict(
            op="event", event="Interrupt", session_id="session", turn_id="turn")))
        await server.call_tool("review_edit", dict(action="workflow", options=dict(
            op="event", event="UserPromptSubmit", session_id="session", turn_id="next")))
        return {"video": "base.mp4"}

    monkeypatch.setattr(RoutedActions, "call", interrupt)
    report = render(server)
    assert report["video"] == "base.mp4" and "review_workflow" not in report
    assert "live_error" in report  # The fake bytes cannot be published as a real video.
    assert event(server, turn="next") == {}


def test_ambiguous_turns_and_missing_output_do_not_guess(draft, monkeypatch):
    server, run = draft
    key(server, session="other")
    respond(monkeypatch, video="base.mp4")
    assert render(server)["review_workflow"]["status"] == "unbound"
    assert event(server, session="other") == {}
    respond(monkeypatch, video="missing.mp4")
    result = render(server)
    assert result["video"] == "missing.mp4" and result["review_workflow"]["status"] == "unbound"
    assert event(server) == {}


def test_discovery_and_compact_contract(draft):
    server, _ = draft
    assert len(asyncio.run(server.list_tools())) == 15
    result = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit"}))
    assert "workflow" in json.loads(result[0].text)["actions"]
    schema = asyncio.run(server.call_tool("project_context", {"guide_for": "review_edit", "action": "workflow"}))
    assert set(json.loads(schema[0].text)["options"]["discriminator"]["mapping"]) == {
        "start", "status", "pause", "resume", "advance", "feedback", "announce", "publish", "library", "remember", "event"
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
    with pytest.raises(ToolError, match="same client session"):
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


@pytest.mark.parametrize("limit", [0])
def test_iteration_ceiling_and_fresh_evidence(draft, limit):
    server, run = draft
    state = call(server, op="start", run=run, baseline="base.mp4", passes=["motion"], max_iterations=limit)
    verify = dict(op="advance", run=run, stage="review", outcome="verified", observation="Checked timing")
    assert state["max_iterations"] == limit
    for index in range(1, limit + 1):
        assert state["iteration"] == index and state["remaining"] == ["motion", "review"]
        state = call(server, op="advance", run=run, stage="motion", outcome="keep", observation="Motion clear")
        if index < limit:
            with pytest.raises(ToolError, match="review_edit.frames"):
                call(server, **verify, next_goal="Check the tail")
            frames(server, "base.mp4")
            state = call(server, **verify, next_goal=f"Check tail {index}", critique=dict(
                stage="motion", frame=6, preserve="Direction", check="Readable landing"))
            verify["assessment"] = "unchanged"
            assert state["goal"] == f"Check tail {index}"
            assert state["last_frame_indices"] == []
    assert state["stage"] == "review" and not state["can_continue"]
    assert state["iteration"] == limit
    with pytest.raises(ToolError, match="review_edit.frames"):
        call(server, **verify)
    frames(server, "base.mp4")
    with pytest.raises(ToolError, match="limit"):
        call(server, **verify, next_goal="One more")
    done = call(server, **verify)
    assert done["status"] == "complete" and done["continuations"] == 0
    assert len(done["history"]) == max(1, 2 * limit)
    with pytest.raises(ToolError, match="status"):
        call(server, **verify)


def test_auto_draft_iteration_restore_resume_and_early_finish(draft, tmp_path, monkeypatch):
    server, run = draft
    with monkeypatch.context() as patch:
        respond(patch, video="base.mp4")
        assert render(server)["review_workflow"]["max_iterations"] == 2
    state = call(server, op="start", run=run, baseline="base.mp4", passes=["story"], max_iterations=4)
    assert state["iteration"] == 1

    def step(stage, outcome, **fields):
        return call(server, op="advance", run=run, stage=stage, outcome=outcome, observation="Checked cut", **fields)
    with pytest.raises(ToolError, match="verified"):
        step("story", "keep", next_goal="Change cut")
    step("story", "rendered", render="v1.mp4")
    frames(server, "v1.mp4")
    state = step("review", "verified", next_goal="Hold the reaction", critique=dict(
        stage="story", frame=3, preserve="Music cue", check="Reaction reads before the cut"))
    assert state["iteration"] == 2 and state["baseline"] == "v1.mp4"
    call(server, op="pause", run=run)
    server = client(tmp_path)
    new_run = key(server, turn="continued")
    state = call(server, op="resume", run=new_run, previous_run=run)
    run = new_run
    assert state["iteration"] == 2 and state["max_iterations"] == 4
    assert state["goal"] == "Hold the reaction"
    (tmp_path / "weak.mp4").write_bytes(b"weak")
    step("story", "rendered", render="weak.mp4")
    frames(server, "weak.mp4")
    (tmp_path / "v1.mp4").write_bytes(b"changed")
    with pytest.raises(ToolError, match="checkpoint changed"):
        step("review", "restore")
    (tmp_path / "v1.mp4").write_bytes(b"v1")
    restored = step("review", "restore")
    assert restored["baseline"] == "v1.mp4" and restored["stage"] == "review"
    with pytest.raises(ToolError, match="review_edit.frames"):
        step("review", "verified")
    frames(server, "v1.mp4")
    done = step("review", "verified")
    assert done["status"] == "complete" and done["iteration"] == 2
    assert done["history"][-2]["after"] == "v1.mp4"
    assert event(server, turn="continued") == {}


def test_critique_optional_and_same_goal_can_be_revisited(draft):
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4", passes=["color"], max_iterations=3)
    final = dict(op="advance", run=run, stage="review", outcome="verified", observation="Highlights clipped")
    for index in range(3):
        call(server, op="advance", run=run, stage="color", outcome="keep", observation="Reviewed")
        frames(server, "base.mp4")
        if index < 2:
            state = call(server, **final, next_goal="Balance highlights", assessment="unchanged")
            assert state["iteration"] == index + 2 and not state["critique"]
    done = call(server, **final, assessment="improved", critique={"frame": 7, "change": "Check the clouds"})
    assert done["status"] == "complete"
    assert len(done["history"][-1]["evidence_notes"]) == 2


def test_audio_and_visual_anchors_are_advisory(draft, monkeypatch):
    import io
    import wave

    from clipflow.sound import sound_review as audio_review

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((2, 2, 48000, 0, "NONE", ""))
        audio.writeframes(bytes(48000))
    monkeypatch.setattr(audio_review, "listen_audio", lambda *args: buffer.getvalue())
    server, run = draft
    call(server, op="start", run=run, baseline="base.mp4", passes=["audio"])
    advance = dict(op="advance", run=run, stage="audio", observation="Impact masks the line")
    final = dict(op="advance", run=run, stage="review", outcome="verified", observation="Missing consonant")
    proposal = dict(next_goal="Duck impact under voice")
    issue = dict(stage="audio", audio_s=1.125, preserve="Room tone", check="Last word audible")

    def listen(name, start):
        result = asyncio.run(server.call_tool("review_edit", dict(action="listen", options=dict(
            path=name, start=start, end=start+1, run=run))))
        assert result[0].type == "audio"

    call(server, **advance, outcome="keep")
    frames(server, "base.mp4")
    listen("v1.mp4", 1)
    assert call(server, op="status", run=run)["audio_windows"] == []
    listen("base.mp4", 1)
    assert call(server, op="status", run=run)["audio_windows"] == [[1, 1.25]]
    with pytest.raises(ToolError, match="Use verified"):
        call(server, op="advance", run=run, stage="review", outcome="blocked", observation="No video player here")
    state = call(server, **final, **proposal, critique=[{**issue, "frame": 3}, {"audio_s": 1.25}])
    assert state["history"][-1]["evidence_notes"] == ["No listening sample here covers 1.25s."]
    call(server, **advance, outcome="rendered", render="v1.mp4")
    frames(server, "v1.mp4")
    listen("v1.mp4", 2)
    done = call(server, **final, assessment="The voice is clearer but the room sounds smaller")
    assert done["status"] == "complete"
    assert done["report"]["audio_windows_sampled"] == 1 and done["report"]["file"] == "v1.mp4"


def test_client_without_hooks_completes_cycles_with_an_issued_key(tmp_path, monkeypatch):
    for name in ("base.mp4", "final.mp4"):
        (tmp_path / name).write_bytes(name.encode())
    server = client(tmp_path)
    assert call(server, op="status")["status"] == "not_started"
    with pytest.raises(ToolError, match="Never invent a run key.*Omit run"):
        call(server, op="start", run="empty-throne", baseline="base.mp4")
    with pytest.raises(ToolError, match="returned by op=start"):
        call(server, op="advance", stage="refine", observation="x", outcome="keep")

    started = call(server, op="start", baseline="base.mp4")
    run = started["run"]
    assert re.fullmatch("[a-f0-9]{32}", run) and started["stage"] == "refine" and started["max_iterations"] == 2
    with pytest.raises(ToolError, match="already started"):
        call(server, op="start", baseline="base.mp4")
    with pytest.raises(ToolError, match="review_edit.frames"):
        call(server, op="advance", stage="refine", observation="Looks fine", outcome="keep")
    for goal in ("Tighten the middle", None):
        frames(server, "base.mp4")
        assert call(server, op="advance", stage="refine", observation="Pacing holds", outcome="keep")["stage"] == "review"
        extra = {"next_goal": goal} if goal else {}
        state = call(server, op="advance", stage="review", observation="Checked", outcome="verified", **extra)
    assert state["status"] == "complete" and state["run"] == run and state["iteration"] == 2

    # The final export of the same edit still gets a last look, and the next edit gets its own key.
    with monkeypatch.context() as patch:
        respond(patch, video="final.mp4")
        last = render(server)["review_workflow"]
    assert (last["run"], last["status"], last["stage"]) == (run, "active", "review")
    frames(server, "final.mp4")
    call(server, op="advance", stage="review", observation="Checked", outcome="verified")
    assert call(server, op="start", baseline="final.mp4")["run"] != run


def test_scoped_inspection_accepts_the_run_key(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SCOPED_INSPECTION", "1")
    (tmp_path / "output").mkdir()
    (tmp_path / "output/base.mp4").write_bytes(b"base")
    server = client(tmp_path)
    run = call(server, op="start", baseline="output/base.mp4")["run"]
    seen = []

    async def record(self, tool, action, options):
        seen.append((action, options))
        return []

    monkeypatch.setattr(RoutedActions, "call", record)
    for action, options in (("listen", {"start": 0, "end": 1}), ("measure", {"start": 0, "end": 1})):
        asyncio.run(server.call_tool("inspect_media", dict(
            action=action, path="output/base.mp4", options=dict(options, run=run))))
    assert [action for action, _ in seen] == ["listen", "measure"]
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("inspect_media", dict(
            action="listen", path="output/base.mp4", options={"start": 0, "end": 1, "run": "guess"})))


def test_hook_takes_over_from_an_issued_key(tmp_path, monkeypatch):
    (tmp_path / "base.mp4").write_bytes(b"base")
    server = client(tmp_path)
    issued = call(server, op="start", baseline="base.mp4")["run"]
    run = key(server)
    respond(monkeypatch, video="base.mp4")
    assert render(server)["review_workflow"]["run"] == run != issued
    # Inside a hooked turn the agent may leave the key out.
    assert call(server, op="start", baseline="base.mp4")["run"] == run
