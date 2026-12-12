"""Validate source capacity and existing audio evidence before paid catalog stages."""

import json
import math
from pathlib import Path
from typing import Optional

from clipflow.application.editing.inspection_cache import cached_safe_spans
from clipflow.application.editing.job import _digest
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.retiming import available_playback_duration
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
    capacities = {
        sid: max((available_playback_duration(a, b) for a, b in safe[str(i)]), default=0)
        for i, sid in enumerate(ids)
    }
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


def chapter_supporting_shortfall(chapters: list, scenes: list, *, min_hold: float = 0.8) -> list[str]:
    """Name chapters whose cited shots cannot fill their budget with one distinct shot per need.

    :returns: One English problem per short chapter; empty when every chapter is covered.
    """
    from clipflow.planning.chapter_assembly import max_distinct_capacity

    length = {s["shot_id"]: s["available_duration"] for s in scenes}
    problems = []
    for i, chapter in enumerate(chapters):
        groups = [
            [dict(shot_id=sid, capacity=length[sid]) for sid in need["supporting_shot_ids"]
             if length.get(sid, 0) >= min_hold]
            for need in chapter["needs"]
        ]
        held = max_distinct_capacity([g for g in groups if g]) or 0.0
        budget = chapter["duration_budget_seconds"]
        if held + 1e-6 < budget:
            # Live 2c57e3c5: one need for a 12 s chapter held 1.8 s, and a revision ignored the feedback.
            problems.append(
                f"Chapter {i} has a {budget:.1f} s budget, but its {len(chapter['needs'])} needs hold at most "
                f"{held:.1f} s: each need becomes one shot no longer than its cited shots. "
                "Add needs that cite other shots until the chapter is covered."
            )
    return problems


def outline_rewinds(chapters: list, scenes: list) -> list[str]:
    """Name needs whose shot goes back past moments the viewer has already seen.

    Uses each need's first cited shot in outline order; a step back to an unseen earlier moment is allowed.
    """
    start = {s["shot_id"]: s["source_start"] for s in scenes}
    shown, problems, index = [], [], 0
    for chapter in chapters:
        for need in chapter["needs"]:
            cited = [start[s] for s in need["supporting_shot_ids"] if s in start]
            if cited:
                t = cited[0]
                # Live b19e89d5: after the tunnel the edit went back to climbing out of the water.
                passed = [s for s in shown[:-1] if s > t]
                if passed:
                    problems.append(
                        f"Need {index} ('{need['purpose']}') goes back to {t:.1f} s, past {len(passed)} moments "
                        f"already shown (latest {max(passed):.1f} s): move it before them, cite a later shot, "
                        "or drop it, unless the brief asks for a flashback."
                    )
                shown.append(t)
            index += 1
    return problems


def outline_walks_list(chapters: list, scenes: list) -> list[str]:
    """Name an outline that cites the scene list from its top, one after another, instead of choosing.

    :param scenes: The scenes as sent, in list order; ``shot_id`` values match the answer's citations.
    """
    index = {s["shot_id"]: i for i, s in enumerate(scenes)}
    cited = [index[s] for c in chapters for n in c["needs"] for s in n["supporting_shot_ids"] if s in index]
    steps = [b - a for a, b in zip(cited, cited[1:])]
    # Live 583d: scenes 0..14 of 58 in list order, purposes written to fit; the fight itself was never cited.
    # A walk that reaches the list's last fifth is a short scope used whole (6616: 10 of 10), not a stop at the top.
    walked = len(steps) >= 5 and cited[0] <= 1 and sum(s == 1 for s in steps) >= 0.8 * len(steps)
    if walked and max(cited) + 1 <= 0.8 * len(scenes):
        return [
            f"Your needs cite scenes {cited[0]}, {cited[1]}, {cited[2]}, ... one after another from the top of "
            "the list. The list is in source order, not ranked: look at each card and cite the shots that "
            "show each need, from anywhere in the list."
        ]
    return []


# A cited shot at or above this measured speech share shows a talking mouth unless a line owns it.
MOSTLY_SPEECH = 0.5


def silent_talkers(chapters: list, scenes: list) -> list[str]:
    """Name needs whose shot is mostly speech that no voice line of the script belongs to.

    :param scenes: The scenes as sent, with ``source_speech`` and ``own_scene_of``.
    """
    by_id = {s["shot_id"]: s for s in scenes}
    needs = [n for c in chapters for n in c["needs"]]
    found = [
        (i, n["purpose"])
        for i, n in enumerate(needs)
        if (s := by_id.get((n["supporting_shot_ids"] or [None])[0]))
        and s.get("source_speech", 0) >= MOSTLY_SPEECH
        and not s.get("own_scene_of")
    ]
    # Live 879b ch0: 5 of 13 needs cited shots at 0.78-0.92 speech; mouths moved with no voice heard.
    if not found:
        return []
    return [
        "Needs " + ", ".join(f"{i} ('{p[:40]}')" for i, p in found) + " show someone talking "
        f"(source_speech at least {MOSTLY_SPEECH}) but no voice line belongs to that shot: the mouth would "
        "move in silence. Cite a quiet shot for them, or a shot that is a line's own scene."
    ]


def supporting_capacity(outline_path, snapshot, *, min_hold: float = 0.8) -> float:
    """Return the most seconds one distinct supporting shot per need can give; needs without a usable shot add nothing.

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
    # Live 6616: one too-short shot zeroed the whole outline and cost a blind retry, though
    # retrieval still finds that need other shots; only usable shots count.
    usable = [g for g in groups if g]
    return (max_distinct_capacity(usable) or 0.0) if usable else 0.0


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


def _chapter_holds(retrieval_path, capacity: dict) -> tuple:
    """Per chapter: its report entry, need count and the longest seconds its needs can hold."""
    report = json.loads(Path(retrieval_path).read_text(encoding="utf-8"))
    caps = capacity["capacities"]
    held, counts = [0.0] * len(report["chapters"]), [0] * len(report["chapters"])
    for p in report["parts"]:
        held[p["chapter_index"]] += max((caps[h["shot_id"]] for h in p["candidates"]), default=0.0)
        counts[p["chapter_index"]] += 1
    return list(zip(report["chapters"], counts, held))


def short_chapters(retrieval_path, capacity: dict, *, min_hold: float = 0.8) -> list[dict]:
    """Chapters whose needs cannot fill their own time budget even with each need's longest candidate.

    Live 1f7d7f7d: three 6.5 s fight chapters of one need each held 1.3–3.2 s, so the 16 s
    dialogue chapter was stretched to 28.8 s over one 25 s shot.
    """
    # Live 5a6bcc65: an outline-wide summary said 0 s missing and 10 of 10 needs while two chapters
    # were short, so the model resent the same outline three times; each chapter gets its own numbers.
    usable = sorted(v for v in capacity["capacities"].values() if v >= min_hold)
    typical = usable[len(usable) // 2] if usable else min_hold
    holds = _chapter_holds(retrieval_path, capacity)
    spare = sum(max(h - c["duration_budget_seconds"], 0) for c, _, h in holds)
    missing_all = sum(max(c["duration_budget_seconds"] - h, 0) for c, _, h in holds)
    result = []
    for i, (c, n, h) in enumerate(holds):
        missing = c["duration_budget_seconds"] - h
        if missing > 1e-6:
            add = f"Add at least {math.ceil(missing / typical)} needs to this chapter"
            # Live dbb56a49: 4.6 s short with 1.1 s spare elsewhere; the model moved budget and lost a revision.
            fix = (
                f"{add}, or lower its budget to {h:.1f} s and give the rest to a chapter with spare footage."
                if spare + 1e-6 >= missing_all
                else f"{add}, showing other scenes; other chapters have only {spare:.1f} s spare, "
                "so moving time cannot close this gap."
            )
            result.append(dict(
                chapter_index=i, purpose=c["purpose"], budget_seconds=c["duration_budget_seconds"], needs=n,
                longest_seconds_its_needs_hold=round(h, 2), missing_seconds=round(missing, 2), fix=fix,
            ))
    return result


def whole_edit_shortfall(retrieval_path, capacity: dict) -> Optional[dict]:
    """The whole-edit gap when all chapters together hold less footage than the edit needs."""
    holds = _chapter_holds(retrieval_path, capacity)
    budget = sum(c["duration_budget_seconds"] for c, _, _ in holds)
    distinct = capacity.get("max_distinct_capacity")
    if distinct is None and capacity["status"] != "feasible":
        # Live 24666a35: added needs shared the same shots, so no need-per-shot assignment existed.
        return dict(budget_seconds=round(budget, 1), fix=(
            "Several needs share the same candidate shots, so not every need can get its own shot: "
            "describe needs that show other scenes."))
    held = sum(h for _, _, h in holds) if distinct is None else min(sum(h for _, _, h in holds), distinct)
    if held + 1e-6 >= budget:
        return None
    return dict(
        budget_seconds=round(budget, 1),
        held_seconds=round(held, 1),
        fix=f"All chapters together hold {held:.1f} s of distinct footage for a {budget:.1f} s edit: "
        "add needs that show other scenes.",
    )


def spare_chapters(retrieval_path, capacity: dict) -> list[dict]:
    """Chapters whose needs can hold more than their budget, with the spare seconds."""
    return [
        dict(chapter_index=i, budget_seconds=c["duration_budget_seconds"], spare_seconds=round(h - c["duration_budget_seconds"], 2))
        for i, (c, _, h) in enumerate(_chapter_holds(retrieval_path, capacity))
        if h > c["duration_budget_seconds"] + 1e-6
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
