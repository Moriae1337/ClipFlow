"""Coordinate bounded Codex edit passes with the workspace visual review journal."""

import json
from typing import Annotated, Literal, Optional, Union

from pydantic import Field, TypeAdapter, model_validator

from clipflow.application.mcp import review_memory as memory
from clipflow.infrastructure.json_io import digest_json

Stage = Literal["story", "audio", "color", "motion", "transitions", "vfx", "typography", "review"]
GUIDES = {
    "story": "Check setup, turning point, reaction and pacing against the brief.",
    "audio": "Listen for intelligible lines, space, sync, and accents that support the scene.",
    "color": "Inspect light, faces and shot continuity in each scene.",
    "motion": "Check motion direction, holds and the landing at normal speed.",
    "transitions": "Inspect both sides of the joins. Test the weakest handoff and check the next action.",
    "vfx": "Compare a local treatment against the clean passage. Protect the focal point.",
    "typography": "Check legibility, timing, occlusion and the underlying action.",
    "review": "Use review_edit.frames on the current baseline. Check sound, joins, opening and ending.",
}
MAX_CONTINUATIONS = 2
MAX_RETRIES = 2
DEFAULT_ITERATIONS = 2


class _Run(memory._Options):
    run: str = Field(pattern="^[0-9a-f]{32}$")


class Start(_Run):
    """Start once on an existing draft. Review always follows the requested passes."""

    op: Literal["start"]
    baseline: str = Field(min_length=1)
    max_iterations: int = Field(
        default=DEFAULT_ITERATIONS, ge=0,
        description="Upper bound on improvement cycles after the draft. Zero queues final review only.",
    )
    passes: list[Stage] = Field(default_factory=lambda: [
        "story", "audio", "color", "motion", "transitions", "vfx", "review"
    ], min_length=1, max_length=8)

    @model_validator(mode="after")
    def ordered(self):
        if len(set(self.passes)) != len(self.passes) or "review" in self.passes[:-1]:
            raise ValueError("Use distinct passes with review last")
        if "review" not in self.passes:
            self.passes.append("review")
        return self


class Control(_Run):
    """Read progress or pause the run before stopping for input or a blocker."""

    op: Literal["status", "pause"]


class Resume(_Run):
    """Resume a paused edit. On a new turn pass its key as run and the paused key as previous_run."""

    op: Literal["resume"]
    previous_run: Optional[str] = Field(default=None, pattern="^[0-9a-f]{32}$")


class Critique(memory._Options):
    """Anchor the issue in observation to one sampled moment on this version."""

    stage: Stage
    frame: Optional[int] = Field(default=None, ge=0)
    audio_s: Optional[float] = Field(default=None, ge=0)
    preserve: str = Field(min_length=1, max_length=200)
    check: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def location(self):
        if self.stage == "review":
            raise ValueError("Choose the editing stage that can address the issue")
        if (self.frame is None) == (self.audio_s is None):
            raise ValueError("Cite one sampled frame or one audio_s in a returned listening window")
        if self.stage == "audio" and self.audio_s is None:
            raise ValueError("Use audio_s for an audio change")
        return self


class Advance(_Run):
    """Report one pass. Attach a recorded comparison for a visual change."""

    op: Literal["advance"]
    stage: Stage
    observation: str = Field(min_length=1, max_length=320)
    outcome: Literal["keep", "compared", "rendered", "verified", "blocked", "restore"]
    next_goal: Optional[str] = Field(default=None, min_length=1, max_length=320,
        description="Only on verified review. Give one remaining issue to start another allowed cycle. Omit to finish.")
    critique: Optional[Critique] = None
    assessment: Optional[Literal["improved", "unchanged"]] = None
    recheck_frame: Optional[int] = Field(default=None, ge=0)
    recheck_audio_s: Optional[float] = Field(default=None, ge=0)
    comparison: Optional[str] = Field(default=None, pattern="^[0-9a-f]{64}$")
    render: Optional[str] = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def valid_outcome(self):
        if (self.outcome == "compared") != bool(self.comparison):
            raise ValueError("Only compared requires a recorded comparison")
        if (self.outcome == "rendered") != bool(self.render):
            raise ValueError("Only rendered requires a new render")
        if self.outcome == "rendered" and self.stage not in ("story", "audio"):
            raise ValueError("Use compare and record for visual revisions")
        if self.next_goal is not None and self.outcome != "verified":
            raise ValueError("Only verified review can request another iteration")
        if self.outcome != "blocked" and (self.stage == "review") != (self.outcome in ("verified", "restore")):
            raise ValueError("Only review uses verified or restore")
        if self.critique and not self.next_goal:
            raise ValueError("Use critique with next_goal")
        if self.assessment and self.outcome != "verified":
            raise ValueError("Report assessment on verified review only")
        if (self.recheck_frame is not None or self.recheck_audio_s is not None) and not self.assessment:
            raise ValueError("Supply a moved location only with an assessment")
        return self


class Event(memory._Options):
    """Codex lifecycle adapter. Never pass prompt or transcript contents."""

    op: Literal["event"]
    event: Literal["UserPromptSubmit", "Stop", "Interrupt"]
    session_id: str = Field(min_length=1, max_length=256)
    turn_id: str = Field(min_length=1, max_length=256)
    stop_hook_active: Optional[bool] = None

    @property
    def run(self) -> str:
        """Derive a turn key with a stable session prefix without storing raw IDs."""
        return digest_json([self.session_id])[:16] + digest_json([self.session_id, self.turn_id])[:16]


REQUEST = TypeAdapter(Annotated[Union[Start, Control, Resume, Advance, Event], Field(discriminator="op")])


def workflow_schema() -> dict:
    """Expose the common selector to compact clients while retaining per-operation constraints."""
    schema = REQUEST.json_schema()
    operations = list(schema["discriminator"]["mapping"])
    return dict(schema, type="object", required=["op"], properties={"op": {"type": "string", "enum": operations}})


def _configure(state, request):
    state["automatic"] = False
    state["max_iterations"] = request.max_iterations
    state["passes"] = list(request.passes)
    state["iteration"] = int(request.max_iterations > 0 and request.passes != ["review"])
    state["remaining"] = list(request.passes) if state["iteration"] else ["review"]
    state["checkpoint"] = [state["baseline"], state["digest"]]


def _can_continue(state):
    return (state["status"] == "active" and not state.get("automatic")
            and 0 < state.get("iteration", 0) < state.get("max_iterations", 0))


def _clear_evidence(state):
    for key in ("last_frame_indices", "sampled_frames", "audio_windows"):
        state.pop(key, None)


def _review_guide(state):
    guide = (" Judge the brief across the whole edit, including untouched scenes. Look for defects, "
             "weak storytelling and missed creative opportunities. Choose the highest-impact issue, "
             "or finish if none justifies a change.")
    if state.get("critique"):
        guide += (" Resample the cited moment and check what had to survive. If retimed, give "
                  "recheck_frame or recheck_audio_s on the new clock. Report assessment "
                  "improved or unchanged with the observed result. If worse, restore and recheck.")
    if _can_continue(state):
        guide += (" To continue, describe the problem and viewer impact in observation, one change in "
                  "next_goal and critique={stage, frame or audio_s, preserve, check}. Use an actual "
                  "sample from this version. Otherwise verify without next_goal.")
    else:
        guide += " Verify without next_goal."
    return guide


def _status(state):
    stage = state["remaining"][0] if state["remaining"] else None
    instruction = GUIDES[stage] if stage and state["status"] == "active" else None
    if instruction and state.get("automatic") and not state["history"]:
        instruction = ("Start workflow on this draft with the user's max_iterations "
                       f"(default {DEFAULT_ITERATIONS}, zero for review only).")
    elif instruction and stage == "review":
        instruction += _review_guide(state)
    elif instruction and state.get("critique", {}).get("stage") == stage:
        instruction += " Address goal here. Protect critique.preserve and test critique.check."
    return dict(run=state["run"], status=state["status"], baseline=state["baseline"],
                iteration=state.get("iteration", 0),
                max_iterations=state.get("max_iterations", DEFAULT_ITERATIONS if state.get("automatic") else 0),
                goal=state.get("goal"), can_continue=_can_continue(state),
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


def _require_sample(state, frame, audio_s):
    if frame is not None:
        if frame not in state.get("sampled_frames", state.get("last_frame_indices", [])):
            raise ValueError("Cite a frame returned by review_edit.frames on this version and iteration")
    elif not any(a <= audio_s < b for a, b in state.get("audio_windows", [])):
        raise ValueError("Cite a time returned by review_edit.listen on this version and iteration")


def _validate_review(state, request):
    """Check evidence provenance without choosing an editorial treatment."""
    if state.get("critique"):
        if not request.assessment:
            raise ValueError("Assess the previous goal as improved or unchanged, or restore if worse")
        previous = state["critique"]
        if request.assessment == "improved" and state["digest"] == state["checkpoint"][1]:
            raise ValueError("The render is unchanged. Report unchanged or review the revised file.")
        if request.recheck_frame is not None and "frame" not in previous:
            raise ValueError("Use recheck_audio_s for the previous audio issue")
        if request.recheck_audio_s is not None and "audio_s" not in previous:
            raise ValueError("Use recheck_frame for the previous visual issue")
        _require_sample(state,
                        previous.get("frame") if request.recheck_frame is None else request.recheck_frame,
                        previous.get("audio_s") if request.recheck_audio_s is None else request.recheck_audio_s)
    elif request.assessment:
        raise ValueError("No previous critique to assess")
    if not request.next_goal:
        return
    critique = request.critique
    if not critique:
        raise ValueError("Pair next_goal with critique including stage, frame or audio_s, preserve and check")
    if critique.stage not in state["passes"]:
        raise ValueError("Choose a stage within the selected passes")
    _require_sample(state, critique.frame, critique.audio_s)
    if request.assessment == "unchanged" and request.next_goal.casefold() == state["goal"].casefold():
        raise ValueError("Change the unsuccessful approach or finish without next_goal")


def _advance(workspace, db, state, request):
    if state["status"] != "active" or state["remaining"][0] != request.stage:
        raise ValueError("Check workflow status before advancing the current pass")
    if memory._digest(memory._media(workspace, state["baseline"])) != state["digest"]:
        raise ValueError("Baseline changed. Restore the locked file or start on a new turn.")
    if request.next_goal and not _can_continue(state):
        raise ValueError("Iteration limit reached. Verify without next_goal to finish.")
    if request.outcome in ("verified", "restore") and not state.get("last_frame_indices"):
        raise ValueError("Use review_edit.frames on the current baseline with this run key before "
                         "verified. Use blocked if images cannot be reviewed.")
    if request.outcome == "verified":
        _validate_review(state, request)
    item = request.model_dump(exclude={"run", "op"}, exclude_none=True)
    item["iteration"] = state.get("iteration", 0)
    item["before"] = state["baseline"]
    retry = False
    if request.comparison:
        row = db.execute("SELECT * FROM trials WHERE id=? AND baseline=? AND verdict IS NOT NULL",
                         (request.comparison, state["digest"])).fetchone()
        if row is None:
            raise ValueError("Record a comparison against the current baseline first")
        if any(t.get("comparison") == request.comparison for t in state["history"]):
            raise ValueError("This comparison was already used in this run")
        trial = memory._recall(workspace, row, {})
        if not trial["candidate_current"]:
            raise ValueError("Candidate changed. Compare the current files again.")
        choice = trial["decision"]["choice"]
        item.update(focus=trial["focus"], decision=trial["decision"])
        if choice == "candidate":
            _clear_evidence(state)
            state.update(baseline=trial["candidate"], digest=row["candidate_hash"])
        elif choice == "retry":
            retry = True
            previous = [t for t in state["history"] if t["stage"] == request.stage and
                        t.get("iteration", 0) == item["iteration"] and t.get("decision", {}).get("choice") == "retry"]
            if any(t["trial_hash"] == row["candidate_hash"] for t in previous):
                raise ValueError("A retry needs a different render")
            item["trial_hash"] = row["candidate_hash"]
            if len(previous) + 1 >= MAX_RETRIES:
                state["status"] = "paused"
    elif request.render:
        path = memory._media(workspace, request.render)
        _clear_evidence(state)
        state.update(baseline=path.relative_to(workspace.root).as_posix(), digest=memory._digest(path))
    if request.outcome == "restore":
        if not state.get("iteration") or state.get("automatic"):
            raise ValueError("No improvement checkpoint to restore")
        path, digest = state["checkpoint"]
        if digest == state["digest"]:
            raise ValueError("Already at the iteration checkpoint")
        if memory._digest(memory._media(workspace, path)) != digest:
            raise ValueError("Iteration checkpoint changed. Restore the original file first.")
        state.update(baseline=path, digest=digest)
        state.pop("critique", None)
        state.pop("goal", None)
        _clear_evidence(state)
    elif request.outcome == "blocked":
        state["status"] = "paused"
    elif request.next_goal:
        state.update(iteration=state["iteration"] + 1, goal=request.next_goal, critique=item["critique"],
                     remaining=list(state["passes"]), checkpoint=[state["baseline"], state["digest"]])
        _clear_evidence(state)
    elif not retry:
        state["remaining"].pop(0)
        if not state["remaining"]:
            state["status"] = "complete"
    item["after"] = state["baseline"]
    state["history"].append(item)


def _resume(workspace, db, request, row):
    previous = request.previous_run or request.run
    if previous != request.run:
        if row or previous[:16] != request.run[:16]:
            raise ValueError("Use an unused turn key from the same Codex session")
        row = db.execute("SELECT state FROM edit_runs WHERE run=?", (previous,)).fetchone()
    if not row:
        raise ValueError("Unknown workflow run")
    state = json.loads(row["state"])
    if state["status"] != "paused":
        raise ValueError("Only a paused workflow can be resumed")
    if memory._digest(memory._media(workspace, state["baseline"])) != state["digest"]:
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
    if not (indices or window) or not memory.history_path(workspace).is_file():
        return
    baseline = path.relative_to(workspace.root).as_posix()
    with memory._history(workspace) as db:
        # Avoid hashing unrelated source footage or holding a write lock during file I/O.
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='edit_runs'").fetchone():
            return
        snapshot = db.execute("SELECT state FROM edit_runs WHERE run=?", (run,)).fetchone()
        if not snapshot:
            return
        current = json.loads(snapshot["state"])
        if current["status"] != "active" or current["baseline"] != baseline:
            return
        digest = memory._digest(path)
        row = _load_run(db, run)
        if not row:
            return
        state = json.loads(row["state"])
        if state["status"] != "active" or state["baseline"] != baseline:
            return
        if digest != state["digest"] or frame_signature(path) != signature:
            raise ValueError("Render changed while sampling. Review the current file again.")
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


def register_render(workspace, run: str, video: str) -> dict:
    """Queue review of a completed edit without replacing an explicit comparison baseline."""
    path = memory._media(workspace, video)
    baseline = path.relative_to(workspace.root).as_posix()
    digest = memory._digest(path)
    with memory._history(workspace) as db:
        row = _load_run(db, run)
        if not row:
            state = _new_state(run, baseline, digest, ["review"])
            state["automatic"] = True
        else:
            state = json.loads(row["state"])
            changed = (state["baseline"], state["digest"]) != (baseline, digest)
            # A candidate is not an accepted revision of a manually managed comparison.
            if changed and (state["status"] == "complete" or
                            (state["status"] == "active" and state.get("automatic"))):
                _clear_evidence(state)
                state.pop("critique", None)
                state.pop("goal", None)
                state.update(status="active", automatic=True, baseline=baseline,
                             digest=digest, remaining=["review"])
        _save_run(db, run, row, state)
        status = _status(state)
        return {k: status[k] for k in ("run", "status", "baseline", "stage", "iteration", "max_iterations", "next")}


def workflow(workspace, options: dict) -> dict:
    """Persist one workflow per Codex session and turn."""
    request = REQUEST.validate_python(options)
    hook = isinstance(request, Event)
    if hook:
        run = request.run
        if request.event == "UserPromptSubmit":
            return {"hookSpecificOutput": {"hookEventName": request.event, "additionalContext": (
                f"ClipFlow turn key {run}. Full renders queue review automatically. Follow the returned "
                "review_workflow. For a targeted fix set task_scope=targeted on the first render. "
                "On explicit continuation of a paused edit, "
                "use op=resume with this run and previous_run=paused key. Ignore for advice."
            )}}
        if not memory.history_path(workspace).is_file():
            return {}
    else:
        run = request.run
    with memory._history(workspace) as db:
        row = _load_run(db, run)
        if isinstance(request, Start):
            path = memory._media(workspace, request.baseline)
            baseline = path.relative_to(workspace.root).as_posix()
            if row:
                state = json.loads(row["state"])
                if not (state.get("automatic") and state["status"] == "active" and
                        not state["history"] and state["baseline"] == baseline and
                        state["digest"] == memory._digest(path)):
                    raise ValueError("Run already started. Use status to resume work.")
            else:
                state = _new_state(run, baseline, memory._digest(path), request.passes)
            _configure(state, request)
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
        return result if hook else _status(state)
