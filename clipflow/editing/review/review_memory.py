"""Keep a workspace-local history of visual trials against a fixed render."""

import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.files import digest_json, file_digest
from clipflow.editing.review.video_inspection import inspect_frames


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


class Compare(Options):
    """Sample two renders at matching elapsed seconds. Reuse the baseline and focus across attempts."""

    baseline: str = Field(min_length=1)
    candidate: str = Field(min_length=1)
    focus: str = Field(min_length=1, max_length=80)
    intent: str = Field(min_length=1, max_length=240)
    timestamps: list[float] = Field(min_length=2, max_length=4)


Choice = Literal["baseline", "candidate", "tie", "retry"]


class Record(Options):
    """Record an editorial observation about returned frames. Give a specific next change for retry."""

    comparison: str = Field(pattern="^[0-9a-f]{64}$")
    choice: Choice
    observation: str = Field(min_length=1, max_length=320)
    next_change: Optional[str] = Field(default=None, min_length=1, max_length=240)

    @model_validator(mode="after")
    def check_retry(self):
        if (self.choice == "retry") != bool(self.next_change):
            raise ValueError("A retry requires next_change. Omit it for other choices.")
        return self


class Memory(Options):
    """Resume the latest trial per focus. Supply one focus to see its attempts newest first."""

    baseline: str = Field(min_length=1)
    focus: Optional[str] = Field(default=None, min_length=1, max_length=80)
    offset: int = Field(default=0, ge=0)


ACTIONS: dict[str, type[Options]] = {"compare": Compare, "record": Record, "memory": Memory}


def history_path(workspace) -> Path:
    """Resolve the journal without creating it for idle lifecycle events."""
    return workspace.contained(workspace.root / "output" / "mcp" / "visual-reviews.sqlite3")


@contextmanager
def open_history(workspace):
    path = history_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA journal_mode=TRUNCATE")
        db.execute("""CREATE TABLE IF NOT EXISTS trials (
            seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, baseline TEXT NOT NULL,
            focus TEXT NOT NULL, request TEXT NOT NULL, candidate_hash TEXT NOT NULL, verdict TEXT
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS review_focus ON trials(baseline, focus, seq)")
        db.row_factory = sqlite3.Row
        yield db


def rendered_video(workspace, name):
    return workspace.video(name, allow_generated=True)


def _summary(row):
    return dict(comparison=row["id"], **json.loads(row["request"]),
                decision=json.loads(row["verdict"]) if row["verdict"] else None)


def recall(workspace, row, hashes):
    item = _summary(row)
    try:
        path = rendered_video(workspace, item["candidate"])
        if path not in hashes:
            hashes[path] = file_digest(path)
        current = hashes[path] == row["candidate_hash"]
    except (OSError, ValueError):
        current = False
    return dict(item, candidate_current=current)


def _next(item):
    if not item["candidate_current"]:
        return "Compare the current render before relying on this observation."
    if item["decision"] is None:
        return "Reopen the same compare request and inspect the sheets before recording."
    if item["decision"]["choice"] == "retry":
        return "Test the proposed change in a new render, then compare the same focus."
    return "Stop this trial. Verify the selected version in the surrounding sequence."


def _compare(workspace, request):
    paths = [rendered_video(workspace, name) for name in (request.baseline, request.candidate)]
    times = request.timestamps
    if times[0] < 0 or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Use increasing, nonnegative video seconds")
    signatures = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    baseline, candidate = map(file_digest, paths)
    if baseline == candidate:
        raise ValueError("The candidate is identical to the baseline")
    samples = [inspect_frames(p, times) for p in paths]
    if signatures != [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]:
        raise ValueError("Render changed while sampling. Compare again.")
    for sample in samples:
        if not sample["sheets"] or len(sample["sheets"]) != 1 or len(set(sample["frame_indices"])) != len(times):
            raise ValueError("Use distinct frames with one sheet per render")
    if samples[0]["sampled_times"] != samples[1]["sampled_times"]:
        raise ValueError("The sampled frame clocks differ. Use aligned renders.")
    data = request.model_dump()
    data.update(baseline=paths[0].relative_to(workspace.root).as_posix(),
                candidate=paths[1].relative_to(workspace.root).as_posix())
    key = digest_json([baseline, candidate, data])
    with open_history(workspace) as db:
        db.execute("""INSERT INTO trials (id,baseline,focus,request,candidate_hash)
                   VALUES (?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                   (key, baseline, request.focus, json.dumps(data), candidate))
        row = db.execute("SELECT * FROM trials WHERE id=?", (key,)).fetchone()
        prior = db.execute("""SELECT * FROM trials WHERE baseline=? AND focus=? AND seq<?
                            ORDER BY seq DESC LIMIT 1""", (baseline, request.focus, row["seq"])).fetchone()
    hashes = {paths[0]: baseline, paths[1]: candidate}
    return dict(**_summary(row), previous=recall(workspace, prior, hashes) if prior else None,
                sampled_times=samples[0]["sampled_times"], sheets=[s["sheets"][0] for s in samples],
                evidence="Sheet 1 baseline, sheet 2 candidate. Sampled frames only. No playback or approval.",
                next="Inspect both sheets. In a workflow use op=advance with outcome=compared, stage, comparison, "
                     "choice and observation. Otherwise use review_edit.record." if not row["verdict"]
                else "Already recorded. Use review_edit.memory for the latest attempt.")


def save_decision(db, request: Record):
    """Save an immutable decision after the caller has checked both renders."""
    decision = request.model_dump(exclude={"comparison"}, exclude_none=True)
    db.execute("UPDATE trials SET verdict=? WHERE id=? AND verdict IS NULL",
               (json.dumps(decision), request.comparison))
    saved = db.execute("SELECT verdict FROM trials WHERE id=?", (request.comparison,)).fetchone()
    if json.loads(saved[0]) != decision:
        raise ValueError("Comparison already has a different decision")
    return decision


def _record(workspace, request):
    with open_history(workspace) as db:
        row = db.execute("SELECT * FROM trials WHERE id=?", (request.comparison,)).fetchone()
        if row is None:
            raise ValueError("Unknown comparison in this workspace")
        paths = json.loads(row["request"])
        for field, digest in (("baseline", row["baseline"]), ("candidate", row["candidate_hash"])):
            if file_digest(rendered_video(workspace, paths[field])) != digest:
                raise ValueError("Render changed since sampling. Compare again.")
        decision = save_decision(db, request)
    return dict(comparison=request.comparison, decision=decision,
                next="Render a distinct candidate and compare the same focus." if request.choice == "retry"
                else "Keep the stronger edit and verify the full passage in context.")


def _memory(workspace, request):
    baseline = file_digest(rendered_video(workspace, request.baseline))
    with open_history(workspace) as db:
        if request.focus:
            rows = db.execute("""SELECT * FROM trials WHERE baseline=? AND focus=?
                               ORDER BY seq DESC LIMIT 6 OFFSET ?""",
                              (baseline, request.focus, request.offset)).fetchall()
        else:
            rows = db.execute("""SELECT * FROM trials WHERE seq IN
                               (SELECT MAX(seq) FROM trials WHERE baseline=? GROUP BY focus)
                               ORDER BY seq DESC LIMIT 6 OFFSET ?""", (baseline, request.offset)).fetchall()
    hashes = {}
    items = [recall(workspace, row, hashes) for row in rows[:5]]
    for index, item in enumerate(items, start=request.offset):
        if not request.focus or index == 0:
            item["next"] = _next(item)
    return dict(trials=items, next_offset=request.offset + 5 if len(rows) > 5 else None,
                evidence="Past editorial notes only. Null decisions are pending. Recheck changed files.")


def review_iteration(workspace, action: str, options: dict) -> dict:
    """Compare, record or resume visual work without changing any edit or its approval."""
    request = ACTIONS[action].model_validate(options)
    return {"compare": _compare, "record": _record, "memory": _memory}[action](workspace, request)
