"""Deterministic frame allocation for a bounded pool of inspected library scenes."""

import math
from collections import Counter

from clipflow.contracts.plan import EditPlan, TimelineClip


def plan_library_cut(candidates, *, query_count, music_path, total_frames, fps, max_source_share):
    """Cover every query without repeating shots or overlapping source candidates.

    This is a bounded greedy draft, not an optimizer or a narrative director.
    None means this candidate pool could not satisfy the constraints.
    """
    minimum = math.ceil(0.5 * fps)
    source_limit = math.ceil(total_frames * max_source_share)
    usable = []
    for item in candidates:
        capacity = library_candidate_capacity(item, fps, source_limit)
        if capacity >= minimum:
            usable.append({**item, "capacity": capacity, "frames": minimum})
    chosen = []
    usage = Counter()

    def add(item):
        if item in chosen or usage[item["source_id"]] + minimum > source_limit:
            return False
        if sum(x["frames"] for x in chosen) + minimum > total_frames:
            return False
        if any(
            x["source_id"] == item["source_id"]
            and max(x["candidate"]["source_start"], item["candidate"]["source_start"])
            < min(x["candidate"]["source_end"], item["candidate"]["source_end"])
            for x in chosen
        ):
            return False
        chosen.append(item)
        usage[item["source_id"]] += minimum
        return True

    # ponytail: bounded greedy anchors; use a solver only if measured selection misses matter.
    # Rare needs get an anchor first; ties preserve the user's query order.
    for query in sorted(range(query_count), key=lambda q: sum(q in c["queries"] for c in usable)):
        if any(query in c["queries"] for c in chosen):
            continue
        if not any(add(c) for c in usable if query in c["queries"]):
            return None

    def capacity():
        capacities = Counter()
        for c in chosen:
            capacities[c["source_id"]] += c["capacity"]
        return sum(min(n, source_limit) for n in capacities.values())

    for item in usable:
        if capacity() >= total_frames:
            break
        add(item)
    if capacity() < total_frames:
        return None
    remaining = total_frames - sum(c["frames"] for c in chosen)
    while remaining:
        advanced = False
        for c in chosen:
            if c["frames"] < c["capacity"] and usage[c["source_id"]] < source_limit:
                c["frames"] += 1
                usage[c["source_id"]] += 1
                remaining -= 1
                advanced = True
                if not remaining:
                    break
        if not advanced:
            return None
    # Alternate sources where possible; keep deterministic query/retrieval order.
    ordered = []
    pending = chosen.copy()
    while pending:
        last = ordered[-1]["source_id"] if ordered else None
        index = next((i for i, c in enumerate(pending) if c["source_id"] != last), 0)
        ordered.append(pending.pop(index))
    return _build_library_timeline(ordered, music_path, total_frames, fps)


def library_candidate_capacity(item, fps, source_limit):
    """Whole output frames inside a measured span, retaining one endpoint guard."""
    start, end = item["safe_span"]
    return min(4 * fps, math.floor((end - start) * fps + 1e-8) - 1, source_limit)


def _build_library_timeline(ordered, music_path, total_frames, fps):
    """Build source-clock trims from a validated ordered frame allocation."""
    clips, selected, cursor = [], [], 0
    for c in ordered:
        start, end = c["safe_span"]
        duration = c["frames"] / fps
        peak = c["candidate"].get("peak_motion_time")
        center = peak if peak is not None and math.isfinite(peak) else (start + end) / 2
        trim = min(max(start, center - duration / 2), end - duration - 1 / fps)
        clip = TimelineClip(
            asset_path=c["candidate"]["file_path"],
            source_start=trim,
            source_end=trim + duration,
            timeline_start=cursor / fps,
            timeline_end=(cursor + c["frames"]) / fps,
        )
        selected.append(
            {
                key: c[key]
                for key in (
                    "source_id",
                    "analysis_id",
                    "analysis_version",
                    "shot_id",
                    "description_key",
                    "queries",
                    "safe_span",
                    "frames",
                    "description",
                )
            }
            | {
                "candidate_range": [c["candidate"]["source_start"], c["candidate"]["source_end"]],
                **clip.model_dump(),
                "reason": "lexical match; inspected span; source share cap",
            }
        )
        clips.append(clip)
        cursor += c["frames"]
    return EditPlan(music_path=str(music_path), music_end=total_frames / fps, clips=clips), selected
