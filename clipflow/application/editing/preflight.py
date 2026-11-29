"""Validate source capacity and existing audio evidence before paid catalog stages."""

import json
import math
from pathlib import Path

from clipflow.application.editing.inspection_cache import cached_safe_spans
from clipflow.application.editing.job import _digest
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning import CUT_MIN_HOLD_SECONDS, prepare_assembly_proposals, prepare_timed_assembly_proposals
from clipflow.scenes import inspect_visual_sources


def _capacity_preflight(
    retrieval_path,
    catalog_path,
    output_path,
    *,
    scene_workers=1,
    points=None,
    offbeat_points=None,
    confirmed_only=False,
    min_hold=CUT_MIN_HOLD_SECONDS,
):
    """Check optimistic distinct capacity before paying to verify candidate images.

    :param points: Music-clock cut points of a fixed window; when given, shots must also time on them.
    :param offbeat_points: Frame-grid fallback points; tried only when ``points`` cannot time the outline.
    :param confirmed_only: Count only candidates whose image check confirmed them.
    :param min_hold: Shortest on-screen hold, the same one assembly and timing use.
    """
    report = json.loads(Path(retrieval_path).read_text(encoding="utf-8"))
    if confirmed_only:
        report["parts"] = [
            dict(p, candidates=[c for c in p["candidates"] if c.get("verdict") == "confirmed"])
            for p in report["parts"]
        ]
    ids = list(dict.fromkeys(h["shot_id"] for p in report["parts"] for h in p["candidates"]))
    with SourceCatalog(catalog_path) as catalog:
        snapshot = catalog.get_source_analysis(report["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != report["analysis_id"]:
            raise ValueError("Preflight analysis changed")
        if fingerprint_source(snapshot["source_path"]) != report["source_id"]:
            raise ValueError("Preflight source changed")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        candidates = [CandidateSegment.model_validate(by_id[sid]["candidate"]) for sid in ids]
    safe = (
        cached_safe_spans(candidates, report["source_id"], Path(catalog_path).resolve().parent,
                          scene_workers=scene_workers, inspect=inspect_visual_sources)
        if ids
        else {}
    )
    capacities = {sid: max((b - a - 1 / 30 for a, b in safe[str(i)]), default=0) for i, sid in enumerate(ids)}
    options = [
        [dict(shot_id=h["shot_id"], capacity=capacities[h["shot_id"]]) for h in p["candidates"]]
        for p in report["parts"]
    ]
    indices = [p["chapter_index"] for p in report["parts"]]
    weights = [c["duration_budget_seconds"] for c in report["chapters"]]
    duration = report["target_duration"]
    search = (
        prepare_assembly_proposals(options, indices, weights, duration=duration, min_hold=min_hold)
        if points is None
        else prepare_timed_assembly_proposals(
            options, indices, weights, points=points, duration=duration, min_hold=min_hold
        )
    )
    if offbeat_points is not None and search["status"] in ("timing_infeasible", "search_budget_exhausted"):
        fallback = prepare_timed_assembly_proposals(
            options, indices, weights, points=offbeat_points, duration=duration, min_hold=min_hold
        )
        search["offbeat_feasible"] = fallback["status"] == "feasible"
    result = dict(
        source_id=report["source_id"],
        analysis_id=report["analysis_id"],
        retrieval_sha256=_digest(retrieval_path),
        capacities=capacities,
        **search,
    )
    write_json_atomic(output_path, result, ensure_ascii=False, overwrite=False)


# Supporting seconds per clip second an outline needs before search (chapter 1 built at 1.14, chapter 2 failed at 0.85).
SUPPORT_MARGIN = 1.1


def supporting_capacity(outline_path, snapshot, *, min_hold: float = 0.8) -> float:
    """Return the most seconds one distinct supporting shot per need can give; 0 when a need has none.

    Uses whole-shot durations minus one frame, as the capacity preflight does.
    """
    from clipflow.planning.chapter_assembly import max_distinct_capacity

    outline = json.loads(Path(outline_path).read_text(encoding="utf-8"))
    length = {
        s["shot_id"]: s["candidate"]["source_end"] - s["candidate"]["source_start"] - 1 / 30 for s in snapshot["shots"]
    }
    groups = [
        [dict(shot_id=sid, capacity=length[sid]) for sid in part["supporting_shot_ids"] if length[sid] >= min_hold]
        for part in outline["parts"]
    ]
    return (max_distinct_capacity(groups) or 0.0) if all(groups) else 0.0


def capacity_guidance(retrieval_path, capacity: dict, *, min_hold: float = 0.8) -> dict:
    """Explain an infeasible plan in outline terms: one distinct shot per need, held at most its capacity.

    :param capacity: Preflight result whose ``capacities`` are safe seconds by shot id.
    :returns: Upper-bound arithmetic for the next outline revision, not a feasibility proof.
    """
    report = json.loads(Path(retrieval_path).read_text(encoding="utf-8"))
    caps = capacity["capacities"]
    best = [max((caps[h["shot_id"]] for h in p["candidates"]), default=0.0) for p in report["parts"]]
    target = report["target_duration"]
    usable = sorted(v for v in caps.values() if v >= min_hold)
    typical = usable[len(usable) // 2] if usable else min_hold
    missing = max(0.0, target - sum(best))
    return dict(
        rule="Each visual need becomes exactly one distinct shot, shown at most for its safe capacity.",
        target_seconds=round(target, 2),
        need_count=len(best),
        best_shot_seconds_per_need=[round(b, 2) for b in best],
        optimistic_total_seconds=round(sum(best), 2),
        missing_seconds=round(missing, 2),
        typical_shot_seconds=round(typical, 2),
        suggested_min_needs=len(best) + math.ceil(missing / typical),
        retrieved_usable_seconds=round(sum(usable), 2),
    )


def short_chapters(retrieval_path, capacity: dict) -> list[dict]:
    """Chapters whose needs cannot fill their own time budget even with each need's longest candidate.

    Live 1f7d7f7d: three 6.5 s fight chapters of one need each held 1.3–3.2 s, so the 16 s
    dialogue chapter was stretched to 28.8 s over one 25 s shot.
    """
    report = json.loads(Path(retrieval_path).read_text(encoding="utf-8"))
    caps = capacity["capacities"]
    held = [0.0] * len(report["chapters"])
    for p in report["parts"]:
        held[p["chapter_index"]] += max((caps[h["shot_id"]] for h in p["candidates"]), default=0.0)
    return [
        dict(chapter_index=i, purpose=c["purpose"], budget_seconds=c["duration_budget_seconds"],
             longest_seconds_its_needs_hold=round(h, 2),
             fix="Each need is one shot: add needs to this chapter or give it less time.")
        for i, (c, h) in enumerate(zip(report["chapters"], held))
        if h + 1e-6 < c["duration_budget_seconds"]
    ]


def _check_interpretation(path, audio, audio_id, duration):
    """Validate cached audio evidence and local window coverage before paid stages."""
    identity = json.loads(path.read_text(encoding="utf-8"))["identity"]
    if identity.get("content_sha256") != audio_id:
        raise ValueError("Cached interpretation belongs to different audio")
    start, end = identity["requested_start"], identity["requested_end"]
    if (
        any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end))
        or start < 0
        or end - start + 1e-8 < duration
    ):
        raise ValueError("Cached interpretation cannot cover the requested duration")
    from clipflow.music import analyze_music_with_activity, interpret_music

    music = analyze_music_with_activity(str(audio), target_window=max(15, duration)).music
    if start > music.best_start or end + 1e-8 < music.best_start + duration:
        raise ValueError("Cached interpretation does not cover the selected music window")

    def forbidden(request):
        raise RuntimeError("Catalog edit forbids new audio-model requests")

    observed = interpret_music(
        str(audio), start, end, model=identity["model"], cache_dir=path.parent, dispatch=forbidden
    )
    if observed.status != "observed" or not observed.provenance.cache_hit:
        raise ValueError("A valid existing audio interpretation cache is required")


def verified_repair_feedback(verified_path, capacity: dict, *, points=None, thin=6, long_shots=6) -> str:
    """Describe a verified shortfall as outline feedback.

    Names the missing seconds, the thinnest needs, long shots the checks rejected with the
    checker's reason, and how long the music runs before its first event.

    :param capacity: Confirmed-only preflight result; ``capacities`` are safe seconds by shot id.
    :param points: Music-clock cut points of the fixed window, if any.
    """
    report = json.loads(Path(verified_path).read_text(encoding="utf-8"))
    caps = capacity["capacities"]
    parts = report["parts"]
    best = [
        max((caps.get(c["shot_id"], 0.0) for c in p["candidates"] if c.get("verdict") == "confirmed"), default=0.0)
        for p in parts
    ]
    target = report["target_duration"]
    weakest = sorted(range(len(best)), key=best.__getitem__)[:thin]
    confirmed = {c["shot_id"] for p in parts for c in p["candidates"] if c.get("verdict") == "confirmed"}
    # Shots already confirmed for another need are in use, not missed footage.
    rejected = sorted(
        {
            c["shot_id"]: c
            for p in parts
            for c in p["candidates"]
            if c.get("verdict") == "rejected" and c["shot_id"] not in confirmed
        }.values(),
        key=lambda c: c["source_start"] - c["source_end"],
    )[:long_shots]
    text = (
        f"\nVerified capacity feedback: image checks confirmed {sum(best):.2f} of {target:.2f} seconds; "
        f"{max(0.0, target - sum(best)):.2f} seconds are missing. Keep the confirmed needs and add needs "
        "that footage in scope can show; never repeat or stretch footage. Thinnest needs (confirmed seconds): "
        + "; ".join(f"{parts[i]['purpose'].rstrip('.')} ({best[i]:.2f})" for i in weakest)
        + ". Long shots the checks rejected, with the reason; a new need may match what they show: "
        + "; ".join(
            f"{c['source_end'] - c['source_start']:.2f} s shot: {c.get('reason', '').rstrip('.')}" for c in rejected
        )
        + "."
    )
    # Live ch2c: the seconds added up, yet three needs had no shot and the feedback said nothing was missing.
    empty = [p["purpose"].rstrip(".") for p, b in zip(parts, best) if b == 0]
    if empty:
        text += (
            f" {len(empty)} needs have no confirmed shot, so the outline cannot be filled as planned"
            " even when the seconds add up: "
            + "; ".join(empty)
            + ". Rewrite each one to match footage in scope, or drop it if the others still fill the duration."
        )
    elif report.get("distinct_assignment_possible") is False:
        shared = set(report.get("shared_candidates", {}))
        crowded = [
            p["purpose"].rstrip(".")
            for p in parts
            if p.get("verified_shot_ids") and set(p["verified_shot_ids"]) <= shared
        ]
        text += (
            " Every need has a confirmed shot, but some can only use the same shots, and each need"
            " needs its own: " + "; ".join(crowded) + ". Give them different footage."
        )
    if points is not None and len(points) > 1:
        text += (
            f" The music has no beat or onset for the first {points[1] - points[0]:.2f} s,"
            " so the first shot needs at least that long."
        )
    return text
