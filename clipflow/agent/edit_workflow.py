"""Coordinate bounded edit passes with the workspace visual review journal."""

import json
import logging
import re
import sqlite3
from typing import Annotated, Literal, Optional, Union
from uuid import uuid4

from pydantic import Field, TypeAdapter, model_validator

from clipflow.agent import edit_defaults, library_offers
from clipflow.agent.live_command import open_for_edit, open_for_render
from clipflow.core.files import digest_json, file_digest
from clipflow.editing.review import edit_map
from clipflow.editing.review import review_memory as memory
from clipflow.live import descriptions as live_descriptions
from clipflow.live import feedback as live_feedback
from clipflow.live import projects as live_projects
from clipflow.live import sketch as live_sketch
from clipflow.live.player_service import FrameIndex
from clipflow.live.versions import existing_snapshot, publish, session_files
from clipflow.setup import taste
from clipflow.setup.settings import DEFAULT_ITERATIONS

logger = logging.getLogger(__name__)

Stage = Literal["refine", "story", "audio", "color", "motion", "transitions", "vfx", "typography", "review"]
GUIDES = {
    "refine": (
        "Review the whole cut afresh with review_edit.frames and listen or playback. "
        "Look for missed opportunities before revisiting earlier notes, regressions and strengths. "
        "Consider rearranging shots, timing, dialogue and ambience, SFX, motion, transitions, "
        "local grading, masks, VFX and graphics as relevant. Respect locks. "
        "Use workflow op=advance, stage=refine and observation. Justify outcome=keep or compare a revision "
        "and use outcome=compared with comparison and choice."
    ),
    "story": "Check setup, turning point, reaction and pacing against the brief.",
    "audio": "Listen for intelligible lines, space, sync, and accents that support the scene.",
    "color": "Inspect light, faces and shot continuity in each scene.",
    "motion": "Check motion direction, holds and the landing at normal speed.",
    "transitions": "Inspect both sides of the joins. Test the weakest handoff and check the next action.",
    "vfx": "Compare a local treatment against the clean passage. Protect the focal point.",
    "typography": "Check legibility, timing, occlusion and the underlying action.",
    "review": "Use review_edit.frames on the current baseline. Check sound, joins, opening and ending. "
              "Use op=advance, stage=review, outcome=verified and observation. Name unconfirmed playback in critique.",
}
MAX_CONTINUATIONS = 2
MAX_RETRIES = 2
START_HINT = ('Start with review_edit(action="workflow", options={"op":"start","baseline":"<first full draft>"}). '
              "Omit run to receive a key.")


class _Run(memory.Options):
    run: str = Field(pattern="^[0-9a-f]{32}$")


def _ordered(passes):
    if len(set(passes)) != len(passes) or "review" in passes[:-1]:
        raise ValueError("Use distinct passes with review last")
    return passes if "review" in passes else [*passes, "review"]


class Start(_Run):
    """Start once on an existing draft. Review always follows the requested passes."""

    op: Literal["start"]
    run: Optional[str] = Field(  # type: ignore[assignment]  # Only the first call may omit the key.
        default=None, pattern="^[0-9a-f]{32}$",
        description="The turn key from a hook. Omit it without a hook to receive a new key.")
    baseline: str = Field(min_length=1)
    live_project: Optional[str] = Field(default=None, min_length=1,
        description="Optional workspace-relative project directory containing output/live.")
    intent: Optional[str] = Field(default=None, description="Short creative direction for this edit.")
    preserve: Optional[list[str]] = Field(default=None, description="User constraints and decisions worth keeping.")
    cut_frames: Optional[list[int]] = Field(default=None, description="Known interior boundaries in zero-based output frames for an external draft.")
    max_iterations: int = Field(
        default=DEFAULT_ITERATIONS, ge=0,
        description="Upper bound on improvement cycles after the draft. Zero queues final review only.",
    )
    iterations: Optional[int] = Field(default=None, ge=1,
        description="Exact number of whole-edit cycles requested instead of max_iterations. No forced changes.")
    passes: list[Stage] = Field(default_factory=lambda: list[Stage](["refine", "review"]), min_length=1, max_length=8)

    @model_validator(mode="after")
    def ordered(self):
        self.passes = _ordered(self.passes)
        if self.iterations is not None:
            if "max_iterations" in self.model_fields_set or self.passes != ["refine", "review"]:
                raise ValueError("Use iterations without max_iterations or a custom pass sequence")
        return self


class Control(_Run):
    """Read progress or pause the run before stopping for input or a blocker."""

    op: Literal["status", "pause"]
    map_offset: Optional[int] = Field(default=None, ge=0, description="On status, return just a page of navigation data.")


class Resume(_Run):
    """Resume a paused edit. On a new turn pass its key as run and the paused key as previous_run."""

    op: Literal["resume"]
    previous_run: Optional[str] = Field(default=None, pattern="^[0-9a-f]{32}$")


class Critique(memory.Options):
    """Optional editorial notes on the whole cut or a passage."""

    note: Optional[str] = None
    change: Optional[str] = None
    preserve: Optional[str] = None
    check: Optional[str] = None
    stage: Optional[str] = None
    frame: Optional[int] = Field(default=None, ge=0)
    audio_s: Optional[float] = Field(default=None, ge=0)


CritiqueNote = Union[str, Critique]


class Advance(_Run):
    """Report one pass. Give a choice to record a comparison in the same call."""

    op: Literal["advance"]
    stage: Stage
    observation: str = Field(min_length=1, max_length=320)
    outcome: Literal["keep", "compared", "rendered", "verified", "blocked", "restore"]
    next_passes: Optional[list[Stage]] = Field(default=None, min_length=1,
        description="With next_goal, choose stages for the next cycle. Review is appended.")
    next_goal: Optional[str] = Field(default=None, min_length=1,
        description="Overall direction for another allowed iteration. Omit to finish.")
    critique: Optional[Union[CritiqueNote, list[CritiqueNote]]] = Field(default=None,
        description="Free text, a structured note or a list of either. Include strengths and creative ideas.")
    assessment: Optional[str] = None
    recheck_frame: Optional[int] = Field(default=None, ge=0)
    recheck_audio_s: Optional[float] = Field(default=None, ge=0)
    comparison: Optional[str] = Field(default=None, pattern="^[0-9a-f]{64}$")
    choice: Optional[memory.Choice] = None
    next_change: Optional[str] = Field(default=None, min_length=1, max_length=240)
    render: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def valid_outcome(self):
        if (self.outcome == "compared") != bool(self.comparison):
            raise ValueError("Only compared requires a comparison")
        if self.choice and not self.comparison:
            raise ValueError("Use choice with a comparison")
        if (self.choice == "retry") != bool(self.next_change):
            raise ValueError("Give next_change only for a retry and always include it then")
        if (self.outcome == "rendered") != bool(self.render):
            raise ValueError("Only rendered requires a new render")
        if self.outcome == "rendered" and self.stage not in ("story", "audio"):
            raise ValueError("Use compare and record for visual revisions")
        if self.next_passes is not None:
            if not self.next_goal:
                raise ValueError("Use next_passes with next_goal")
            self.next_passes = _ordered(self.next_passes)
        if self.next_goal is not None and self.outcome != "verified":
            raise ValueError("Only verified review can request another iteration")
        if self.outcome != "blocked" and (self.stage == "review") != (self.outcome in ("verified", "restore")):
            raise ValueError("Only review uses verified or restore")
        return self


class Event(memory.Options):
    """Client lifecycle adapter. Never pass prompt or transcript contents."""

    op: Literal["event"]
    # SessionStart reports a compacted conversation from clients that send no window with their calls.
    event: Literal["UserPromptSubmit", "Stop", "Interrupt", "SessionStart"]
    session_id: str = Field(min_length=1, max_length=256)
    turn_id: str = Field(min_length=1, max_length=256)
    stop_hook_active: Optional[bool] = None

    @property
    def run(self) -> str:
        """Derive a turn key with a stable session prefix without storing raw IDs."""
        return digest_json([self.session_id])[:16] + digest_json([self.session_id, self.turn_id])[:16]


class Feedback(memory.Options):
    """Read Live comments without a run or respond to one using its current version."""

    op: Literal["feedback"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    offset: int = Field(default=0, ge=0)
    id: Optional[str] = Field(default=None, pattern="^[a-f0-9]{32}$")
    version: Optional[int] = Field(default=None, ge=1)
    status: Optional[Literal["in_progress", "addressed", "needs_review"]] = None
    reply: Optional[str] = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def complete(self):
        fields = (self.id, self.version, self.status, self.reply)
        if any(fields) and not all(fields):
            raise ValueError("Send id, version, status and reply together")
        return self


class Announce(memory.Options):
    """Name a new edit in the Live player, or change only its phrase on a revision."""

    op: Literal["announce"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    title: Optional[str] = Field(default=None, min_length=1, max_length=70,
        description="Starts a new Live session and hides earlier versions. Omit on a revision.")
    phrase: Optional[str] = Field(default=None, min_length=1, max_length=80)

    @model_validator(mode="after")
    def complete(self):
        if self.title is None and self.phrase is None:
            raise ValueError("Send a title, a phrase or both")
        return self


class Publish(memory.Options):
    """Show a finished MP4 as a new Live version, or describe a version already in output/live."""

    op: Literal["publish"]
    live_project: Optional[str] = Field(default=None, min_length=1)
    video: str = Field(min_length=1)
    task_scope: Optional[Literal["full_edit", "targeted"]] = None
    why: str = Field(description="What changed, where in seconds and why. The player's replay shows it.")


class Remember(memory.Options):
    """Save one rule of the user's taste for all projects, only after the user agreed to it."""

    op: Literal["remember"]
    rule: Optional[str] = Field(default=None, min_length=1, max_length=taste.MAX_RULE_CHARS,
        description="One short rule in English that suits any video. Omit to remove replace or list the rules.")
    replace: Optional[str] = Field(default=None, min_length=1, description="Exact text of the saved rule to change.")


REQUEST: TypeAdapter = TypeAdapter(Annotated[Union[Start, Control, Resume, Advance, Feedback, Announce, Publish,
                                                library_offers.Library, Remember, Event],
                                Field(discriminator="op")])


def workflow_schema() -> dict:
    """Expose the common selector to compact clients while retaining per-operation constraints."""
    schema = REQUEST.json_schema()
    operations = list(schema["discriminator"]["mapping"])
    return dict(schema, type="object", required=["op"], properties={"op": {"type": "string", "enum": operations}})


def _configure(state, request):
    state.pop("provisional", None)
    state.pop("candidate", None)
    state["direction"] = request.model_dump(include={"intent", "preserve", "live_project"}, exclude_none=True)
    state["automatic"] = False
    state["exact"] = request.iterations is not None
    ceiling = (request.max_iterations if "max_iterations" in request.model_fields_set
               else edit_defaults.edit_cycles(DEFAULT_ITERATIONS))
    state["max_iterations"] = request.iterations or ceiling
    state["passes"] = list(request.passes)
    state["iteration"] = int(state["max_iterations"] > 0 and request.passes != ["review"])
    state["remaining"] = list(request.passes) if state["iteration"] else ["review"]
    state["checkpoint"] = [state["baseline"], state["digest"]]


def _can_continue(state):
    return (state["status"] == "active" and not state.get("automatic")
            and 0 < state.get("iteration", 0) < state.get("max_iterations", 0))


def _clear_evidence(state):
    for key in ("last_frame_indices", "sampled_frames", "audio_windows"):
        state.pop(key, None)


def _review_guide(state):
    guide = (" Judge the whole edit against the brief, including untouched scenes. Use critique for "
             "strengths, concerns and creative ideas at any scale. Cite moments when useful.")
    if state.get("goal"):
        guide += " Revisit the intended effect and any trade-offs. Restore if the previous cut worked better."
    if _can_continue(state) and state.get("exact"):
        guide += " Verify to begin the next whole-edit cycle automatically. Optional next_goal guides it."
    elif _can_continue(state):
        guide += " Set next_goal to continue and optionally next_passes for relevant stages only. Omit next_goal to finish."
    else:
        guide += " Verify without next_goal."
    return guide


def _status(state, include_map=True):
    stage = state["remaining"][0] if state["remaining"] else None
    instruction = GUIDES[stage] if stage and state["status"] == "active" else None
    if instruction and stage == "review":
        instruction += _review_guide(state)
    elif instruction and stage == "refine" and state.get("candidate"):
        instruction = ("Use review_edit.compare with baseline, candidate, focus, intent and 2-4 timestamps. "
                       "Inspect both, then workflow op=advance with stage=refine, outcome=compared, "
                       "comparison, choice and observation. Include next_change only for retry.")
    elif instruction and state.get("goal"):
        instruction += " Consider the iteration goal and relevant critique within the brief."
    context = {}
    if state["status"] in ("complete", "paused"):
        context["report"] = dict(
            file=state["baseline"],
            comparisons=sum("comparison" in step for step in state["history"]),
            frames_sampled=len(state.get("sampled_frames", state.get("last_frame_indices", []))),
            audio_windows_sampled=len(state.get("audio_windows", [])),
            guidance="Report the chosen version, changes or reason to keep, checks and gaps. "
                     "Samples do not prove playback." if state.get("audio_windows") else
                     "Report the version, decisions and missing checks. No audio sample logged for this file.")
    if state.get("candidate"):
        context["candidate"] = state["candidate"]
    if state.get("direction"):
        context["direction"] = state["direction"]
    if include_map:
        context["edit_map"] = edit_map.page(state)
    return dict(**context, run=state["run"], status=state["status"], baseline=state["baseline"],
                iteration=state.get("iteration", 0),
                max_iterations=state.get(
                    "max_iterations", edit_defaults.edit_cycles(DEFAULT_ITERATIONS) if state.get("automatic") else 0),
                goal=state.get("goal"), can_continue=_can_continue(state), exact=state.get("exact", False),
                critique=state.get("critique"), audio_windows=state.get("audio_windows", []),
                stage=stage, remaining=state["remaining"], history=state["history"],
                continuations=state["continuations"], limit=MAX_CONTINUATIONS,
                last_frame_indices=state.get("last_frame_indices", []),
                next=instruction)


def _stop(state, event, run):
    """Only advance an armed turn once per distinct unit of progress."""
    if state["status"] != "active":
        return {}
    if event.event == "Interrupt":
        state["status"] = "paused"
        return {}
    count = state["continuations"]
    if event.stop_hook_active is None or event.stop_hook_active != (count > state.get("turn_start_count", 0)):
        return {}
    if count >= MAX_CONTINUATIONS or state["last_stop"] == len(state["history"]):
        state["status"] = "paused"
        return {}
    stage = state["remaining"][0]
    state["last_stop"] = len(state["history"])
    state["continuations"] += 1
    # Stop reasons become new user prompts. Only emit fixed instructions and a derived identifier.
    return {"decision": "block", "reason": (
        f'Continue the current ClipFlow edit within its existing scope and locks. '
        f'Call review_edit(action="workflow", options={{"op":"status","run":"{run}"}}). '
        f'Next pass: {stage}. {GUIDES[stage]} Complete remaining passes in this turn. '
        'Pause if blocked or waiting for the user. Respect cancellation.'
    )}


def _review_notes(state, item):
    """Keep factual caveats separate from creative decisions."""
    notes = []
    critique = item.get("critique")
    for entry in critique if isinstance(critique, list) else [critique]:
        if not isinstance(entry, dict):
            continue
        if "frame" in entry and entry["frame"] not in state.get("sampled_frames", state.get("last_frame_indices", [])):
            notes.append(f"Frame {entry['frame']} was not sampled here.")
        if "audio_s" in entry and not any(a <= entry["audio_s"] < b for a, b in state.get("audio_windows", [])):
            notes.append(f"No listening sample here covers {entry['audio_s']}s.")
    if item.get("assessment") == "improved" and state.get("checkpoint", [None, None])[1] == state["digest"]:
        notes.append("The file is identical to the iteration checkpoint.")
    if notes:
        item["evidence_notes"] = notes


def _check_advance(workspace, state, request):
    """Reject a pass that is out of turn, based on a changed file or reported without looking."""
    if state["status"] != "active" or state["remaining"][0] != request.stage:
        raise ValueError("Check workflow status before advancing the current pass")
    if file_digest(memory.rendered_video(workspace, state["baseline"])) != state["digest"]:
        raise ValueError("Baseline changed. Restore the locked file or start on a new turn.")
    if request.next_goal and not _can_continue(state):
        raise ValueError("Iteration limit reached. Verify without next_goal to finish.")
    if state.get("exact") and request.next_passes is not None:
        raise ValueError("Exact iterations always revisit the whole edit")
    refining = request.stage == "refine" and request.outcome != "blocked"
    if (refining or request.outcome in ("verified", "restore")) and not state.get("last_frame_indices"):
        raise ValueError("Use review_edit.frames on the current baseline with this run key before "
                         "advancing. Use blocked if images cannot be reviewed.")
    if (request.stage == "review" and request.outcome == "blocked"
            and state.get("last_frame_indices") and state.get("audio_windows")):
        # A run ended here although frames and sound were checked, since no client plays video.
        raise ValueError("Frames and sound of this cut were sampled, which is enough to finish the review. Use "
                         "verified and name what stays unconfirmed, such as continuous playback, in critique. "
                         "To wait for the user, use op=pause.")


def _use_comparison(workspace, db, state, request, item) -> bool:
    """Apply a recorded comparison's decision; a retry keeps the current pass open.

    Returns:
        Whether the same pass needs another attempt.
    """
    row = db.execute("SELECT * FROM trials WHERE id=? AND baseline=?",
                     (request.comparison, state["digest"])).fetchone()
    if row is None or not (request.choice or row["verdict"]):
        raise ValueError("Record a comparison against the current baseline first")
    if any(t.get("comparison") == request.comparison for t in state["history"]):
        raise ValueError("This comparison was already used in this run")
    trial = memory.recall(workspace, row, {})
    if not trial["candidate_current"]:
        raise ValueError("Candidate changed. Compare the current files again.")
    if request.choice:
        # The current baseline was checked by _check_advance. Verify any distinct copy too.
        if (trial["baseline"] != state["baseline"]
                and file_digest(memory.rendered_video(workspace, trial["baseline"])) != state["digest"]):
            raise ValueError("Render changed since sampling. Compare again.")
        trial["decision"] = memory.save_decision(db, memory.Record(
            comparison=request.comparison, choice=request.choice,
            observation=request.observation, next_change=request.next_change))
    choice = trial["decision"]["choice"]
    item.update(focus=trial["focus"], decision=trial["decision"])
    if choice == "candidate":
        _clear_evidence(state)
        state.update(baseline=trial["candidate"], digest=row["candidate_hash"])
    if choice == "retry":
        previous = [t for t in state["history"] if t["stage"] == request.stage and
                    t.get("iteration", 0) == item["iteration"] and t.get("decision", {}).get("choice") == "retry"]
        if any(t["trial_hash"] == row["candidate_hash"] for t in previous):
            raise ValueError("A retry needs a different render")
        item["trial_hash"] = row["candidate_hash"]
        if len(previous) + 1 >= MAX_RETRIES:
            state["status"] = "paused"
    return choice == "retry"


def _restore_checkpoint(workspace, state):
    """Return to the cut that this iteration started from."""
    if not state.get("iteration") or state.get("automatic"):
        raise ValueError("No improvement checkpoint to restore")
    path, digest = state["checkpoint"]
    if digest == state["digest"]:
        raise ValueError("Already at the iteration checkpoint")
    if file_digest(memory.rendered_video(workspace, path)) != digest:
        raise ValueError("Iteration checkpoint changed. Restore the original file first.")
    state.update(baseline=path, digest=digest)
    state.pop("critique", None)
    state.pop("goal", None)
    _clear_evidence(state)


def _advance(workspace, db, state, request):
    """Record one pass and move to the next pass, the next iteration or the end."""
    _check_advance(workspace, state, request)
    item = request.model_dump(exclude={"run", "op", "choice", "next_change"}, exclude_none=True)
    _review_notes(state, item)
    item["iteration"] = state.get("iteration", 0)
    item["before"] = state["baseline"]
    retry = False
    if request.comparison:
        retry = _use_comparison(workspace, db, state, request, item)
    elif request.render:
        path = memory.rendered_video(workspace, request.render)
        _clear_evidence(state)
        state.update(baseline=path.relative_to(workspace.root).as_posix(), digest=file_digest(path))
    if request.outcome == "restore":
        _restore_checkpoint(workspace, state)
    elif request.outcome == "blocked":
        state["status"] = "paused"
    elif request.next_goal or (state.get("exact") and request.outcome == "verified" and _can_continue(state)):
        state.update(iteration=state["iteration"] + 1, goal=request.next_goal, critique=item.get("critique"),
                     remaining=list(request.next_passes or state["passes"]), checkpoint=[state["baseline"], state["digest"]])
        _clear_evidence(state)
    elif not retry:
        state["remaining"].pop(0)
        if not state["remaining"]:
            state["status"] = "complete"
            if "critique" in item:
                state["critique"] = item["critique"]
    state.pop("provisional", None)
    if request.outcome != "blocked":
        state.pop("candidate", None)
    if state["digest"] not in state.get("maps", {}):
        edit_map.bind(state, workspace, memory.rendered_video(workspace, state["baseline"]), state["digest"])
    item["after"] = state["baseline"]
    state["history"].append(item)


def _resume(workspace, db, request, row):
    previous = request.previous_run or request.run
    if previous != request.run:
        if row or previous[:16] != request.run[:16]:
            raise ValueError("Use an unused turn key from the same client session")
        row = db.execute("SELECT state FROM edit_runs WHERE run=?", (previous,)).fetchone()
    if not row:
        raise ValueError("Unknown workflow run")
    state = json.loads(row["state"])
    if state["status"] != "paused":
        raise ValueError("Only a paused workflow can be resumed")
    if file_digest(memory.rendered_video(workspace, state["baseline"])) != state["digest"]:
        raise ValueError("Baseline changed. Restore the locked file before resuming.")
    if previous != request.run:
        state["status"] = "transferred"
        db.execute("UPDATE edit_runs SET state=? WHERE run=?", (json.dumps(state), previous))
        state.update(run=request.run, turn_start_count=state["continuations"])
    state["status"] = "active"
    return state


def _new_state(run, baseline, digest, passes):
    return dict(run=run, status="active", baseline=baseline, digest=digest, remaining=passes,
                history=[], continuations=0, last_stop=-1)


def _load_run(db, run):
    db.execute("CREATE TABLE IF NOT EXISTS edit_runs (run TEXT PRIMARY KEY, state TEXT NOT NULL)")
    db.execute("BEGIN IMMEDIATE")
    return db.execute("SELECT state FROM edit_runs WHERE run=?", (run,)).fetchone()


def _save_run(db, run, row, state):
    encoded = json.dumps(state)
    if row is None or row["state"] != encoded:
        db.execute("INSERT OR REPLACE INTO edit_runs VALUES (?,?)", (run, encoded))


def record_samples(workspace, run, path, signature, indices=None, window=None):
    """Record the latest successful sample only for the same active run and unchanged file."""
    record_sample_batch([(workspace, run, path, signature, indices, window)])


def record_sample_batch(evidence):
    """Commit ordered samples for a single render after one revision check."""
    samples = [item for item in evidence if item[4] or item[5]]
    if not samples:
        return
    workspace, run, path, signature = samples[0][:4]
    if any(item[:4] != samples[0][:4] for item in samples[1:]):
        raise ValueError("Review samples must share one run and unchanged render")
    if not memory.history_path(workspace).is_file():
        return
    baseline = path.relative_to(workspace.root).as_posix()
    with memory.open_history(workspace) as db:
        # Avoid hashing unrelated source footage or holding a write lock during file I/O.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='edit_runs'").fetchone():
            return
        snapshot = db.execute("SELECT state FROM edit_runs WHERE run=?", (run,)).fetchone()
        if not snapshot:
            return
        current = json.loads(snapshot["state"])
        if current["status"] != "active" or current["baseline"] != baseline:
            return
        digest = file_digest(path)
        row = _load_run(db, run)
        if not row:
            return
        state = json.loads(row["state"])
        if state["status"] != "active" or state["baseline"] != baseline:
            return
        if digest != state["digest"] or frame_signature(path) != signature:
            raise ValueError("Render changed while sampling. Review the current file again.")
        for _, _, _, _, indices, window in samples:
            if indices:
                state["last_frame_indices"] = indices
                state["sampled_frames"] = sorted(set(state.get("sampled_frames", [])).union(indices))
            if window:
                state.setdefault("audio_windows", []).append(window)
        _save_run(db, run, row, state)


def frame_signature(path):
    """Detect file replacement between the start and end of frame sampling."""
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def register_render(workspace, run: str, video: str, report=None, live_project=None) -> dict:
    """Start the user's passes and keep the sampled draft stable across revisions."""
    path = memory.rendered_video(workspace, video)
    baseline = path.relative_to(workspace.root).as_posix()
    digest = file_digest(path)
    with memory.open_history(workspace) as db:
        row = _load_run(db, run)
        if not row:
            request = Start(op="start", baseline=baseline, live_project=live_project)
            state = _new_state(run, baseline, digest, request.passes)
            _configure(state, request)
            state["provisional"] = True
        else:
            state = json.loads(row["state"])
            changed = (state["baseline"], state["digest"]) != (baseline, digest)
            # A picture export may still be waiting for its mix. Once sampled, keep it for A/B.
            if (changed and state["status"] == "active" and state.get("provisional")
                    and (not state["iteration"] or not state.get("last_frame_indices"))):
                _clear_evidence(state)
                state.update(baseline=baseline, digest=digest, checkpoint=[baseline, digest])
            elif changed and (state["status"] == "complete" or
                            (state["status"] == "active" and state.get("automatic"))):
                _clear_evidence(state)
                state.pop("critique", None)
                state.pop("goal", None)
                state.update(status="active", automatic=True, exact=False, baseline=baseline,
                             digest=digest, remaining=["review"])
            elif (state["status"] == "active" and state["remaining"][0] == "refine"
                  and digest != state["digest"] and baseline != state["baseline"]):
                state["candidate"] = baseline
        if state["status"] == "active":
            edit_map.bind(state, workspace, path, digest, report)
        _save_run(db, run, row, state)
        status = _status(state)
        return {k: status[k] for k in ("run", "status", "baseline", "candidate", "stage", "iteration",
                                       "max_iterations", "next", "edit_map") if k in status}


def live_folder(workspace, project):
    """Return the folder of versions of the workspace, or of one project inside it."""
    root = workspace.contained(workspace.root / (project or "."))
    if project and not root.is_dir():
        raise ValueError("Choose a project directory inside the workspace")
    return workspace.contained(root / "output/live")


def publish_version(workspace, request):
    """Show a finished MP4 as a new version, or describe one that is already in the folder."""
    video = memory.rendered_video(workspace, request.video)
    folder = live_folder(workspace, request.live_project)
    existing = video if video.parent == folder else existing_snapshot(workspace, folder, video)
    if existing:
        video = existing
        live_descriptions.describe(existing, request.why)
    else:
        video = publish(video, folder, why=request.why)
    return dict(video=video.relative_to(workspace.root).as_posix())


def _drawings(folder, page, pictures: bool) -> list[bytes]:
    """Replace stored drawings with their positions and return the pictures of the open ones."""
    sheets, clocks = [], {}
    for note in page:
        sketch = note.get("sketch")
        if not sketch:
            continue
        note["sketch"] = live_sketch.summary(sketch)
        if not pictures or note["status"] == "addressed":
            continue
        try:
            if note["video"] not in clocks:
                clocks[note["video"]] = FrameIndex(folder / note["video"])
            sheets.append(live_sketch.sheet(clocks[note["video"]].pixels(sketch["frame"]), sketch["marks"]))
            note["sketch"]["sheet"] = len(sheets)
        except Exception as exc:  # The comment and positions still reach the agent without the picture.
            note["sketch"]["error"] = f"Drawing picture unavailable: {exc}"
    return sheets


def attach_feedback(workspace, result, request=None):
    """Keep user text in tool data, never in a hook or an executable instruction."""
    project = request.live_project if request else result.get("direction", {}).get("live_project")
    folder = live_folder(workspace, project)
    if request and request.id:
        live_feedback.update(folder, request.id, request.version, request.status, request.reply)
    if not request and not (folder / live_feedback.DB).is_file():
        return result
    info = None
    if result.get("baseline"):
        path = memory.rendered_video(workspace, result["baseline"])
        info = live_feedback.navigation(path)
        if path.parent == folder:
            info = live_feedback.read_navigation(path)
    notes = live_feedback.notes(folder, include_resolved=False, info=info)
    offset = request.offset if request else 0
    if notes or request:
        page = notes[offset:offset + 8]
        sheets = _drawings(folder, page, pictures=bool(request and not request.id))
        if sheets:
            result["sheets"] = sheets
        for note in page:
            note["video"] = (folder / note["video"]).relative_to(workspace.root).as_posix()
        result["feedback"] = dict(items=page, total=len(notes),
                                  next_offset=offset + 8 if offset + 8 < len(notes) else None)
        if request and folder.is_dir() and (files := list(session_files(folder).values())):
            result["feedback"].update(initial=files[0].relative_to(workspace.root).as_posix(),
                                      latest=files[-1].relative_to(workspace.root).as_posix())
    return result


def describe_versions(workspace, event, result: dict) -> dict:
    """Track turns and, when nothing else continues the agent, ask for missing version descriptions.

    Hook failures must never stop the agent, so this only ever adds a reason or returns `result`.
    """
    try:
        if event.event == "UserPromptSubmit":
            live_descriptions.turn_started(workspace.root, event.run)
        elif event.event == "Stop" and not result:
            return live_descriptions.stop_reason(workspace.root, event.run)
    except Exception as error:  # A lifecycle hook must not fail the turn.
        logger.warning("Version descriptions were skipped: %s", error)
    return result


def workflow(workspace, options: dict) -> dict:
    """Expose active project feedback alongside the current workflow."""
    if options.get("op") == "library":
        return library_offers.resolve(workspace, library_offers.Library.model_validate(options))
    if options.get("op") == "feedback":
        return attach_feedback(workspace, {}, Feedback.model_validate(options))
    if options.get("op") == "announce":
        news = Announce.model_validate(options)
        folder = live_folder(workspace, news.live_project)
        live_projects.announce(folder, news.title, news.phrase)
        if news.title is not None:
            open_for_edit(folder, workspace.root)
        return news.model_dump(include={"title", "phrase"}, exclude_none=True)
    if options.get("op") == "publish":
        version = Publish.model_validate(options)
        shown = publish_version(workspace, version)
        open_for_render(live_folder(workspace, version.live_project), workspace.root)
        return shown
    if options.get("op") == "remember":
        rule = Remember.model_validate(options)
        return taste.remember(rule.rule, rule.replace)
    result = _workflow(workspace, options)
    if options.get("op") == "event":
        return describe_versions(workspace, Event.model_validate(options), result)
    if "map_offset" in options:
        return result
    try:
        return attach_feedback(workspace, result)
    except (OSError, ValueError, LookupError, TypeError, sqlite3.Error):
        return dict(result, feedback_error="Live comments unavailable. Retry op=feedback.")


def is_active(workspace, run: str) -> bool:
    """Tell whether a run still has passes to finish."""
    if not memory.history_path(workspace).is_file():
        return False
    with memory.open_history(workspace) as db:
        row = _load_run(db, run)
        return bool(row) and json.loads(row["state"])["status"] == "active"


def _check_key(options: dict):
    """Explain a missing or invented run key before the schema rejects it."""
    given = options.get("run")
    # Without a hook one agent invented a key, another sent none. Both gave up on the
    # raw validation error and delivered without a single review cycle.
    if given is None and options["op"] != "start":
        raise ValueError("Pass the run key returned by op=start. " + START_HINT)
    if given is not None and not (isinstance(given, str) and re.fullmatch("[0-9a-f]{32}", given)):
        raise ValueError("Never invent a run key. " + START_HINT)


def _start(workspace, run, request, row) -> dict:
    """Begin the requested passes on a draft, or take over its automatic review."""
    if request.live_project:
        live_folder(workspace, request.live_project)
    path = memory.rendered_video(workspace, request.baseline)
    baseline = path.relative_to(workspace.root).as_posix()
    if row:
        state = json.loads(row["state"])
        if not ((state.get("provisional") or state.get("automatic")) and state["status"] == "active" and
                not state["history"] and state["baseline"] == baseline and
                state["digest"] == file_digest(path)):
            raise ValueError("Run already started. Use status to resume work.")
    else:
        state = _new_state(run, baseline, file_digest(path), request.passes)
    _configure(state, request)
    edit_map.bind(state, workspace, path, state["digest"], cut_frames=request.cut_frames)
    return state


def _progress(workspace, state, request) -> dict:
    """Report a run's status with a page of its edit map."""
    # A replaced draft invalidates navigation, but progress must stay readable.
    try:
        current = file_digest(memory.rendered_video(workspace, state["baseline"])) == state["digest"]
    except (OSError, ValueError):
        current = False
    data = edit_map.page(state, request.map_offset or 0) if current else {"source": "stale"}
    if request.map_offset is not None:
        return dict(baseline=state["baseline"], edit_map=data)
    return dict(_status(state, include_map=False), edit_map=data)


def _workflow(workspace, options: dict) -> dict:
    """Persist one workflow per client session and turn, or per key issued here for a client without hooks."""
    if options.get("op") in ("start", "status", "pause", "resume", "advance"):
        if options.get("run") is None and options["op"] == "status":
            return dict(status="not_started", next=START_HINT)
        _check_key(options)
    request = REQUEST.validate_python(options)
    hook = isinstance(request, Event)
    if hook:
        run = request.run
        if request.event == "UserPromptSubmit":
            return {"hookSpecificOutput": {"hookEventName": request.event, "additionalContext": (
                f"ClipFlow turn key {run}. Full renders start the workflow automatically. Follow the returned "
                "review_workflow. For a targeted fix set task_scope=targeted on the first render. "
                "On explicit continuation of a paused edit, "
                "use op=resume with this run and previous_run=paused key. Ignore for advice."
            )}}
        if request.event == "SessionStart" or not memory.history_path(workspace).is_file():
            return {}
    else:
        run = request.run or uuid4().hex
    with memory.open_history(workspace) as db:
        row = _load_run(db, run)
        if isinstance(request, Start):
            state = _start(workspace, run, request, row)
        elif isinstance(request, Resume):
            state = _resume(workspace, db, request, row)
        elif row is None:
            if hook:
                return {}
            raise ValueError("Unknown workflow run")
        else:
            state = json.loads(row["state"])
        if hook:
            result = _stop(state, request, run)
        elif isinstance(request, Advance):
            _advance(workspace, db, state, request)
        elif request.op == "pause" and state["status"] == "active":
            state["status"] = "paused"
        _save_run(db, run, row, state)
    if hook:
        return result
    if isinstance(request, Control) and request.op == "status":
        return _progress(workspace, state, request)
    show = not isinstance(request, Advance) or state["remaining"][:1] == ["review"] or request.next_goal
    return _status(state, include_map=bool(show))
