"""Pure source-reference and distinct-assignment checks for catalog outlines."""

import json
import math
from typing import Any, Literal

from clipflow.application.editing.models import AssemblyDecision, SequenceOutline


def validate_sequence_outline(raw, known_ids, duration, chapter_count):
    """Validate evidence references and normalize positive budgets without dropping chapters."""
    from clipflow.catalog.search import query_terms

    outline = SequenceOutline.model_validate_json(raw)
    if (
        outline.status == "ready"
        and len(outline.chapters) != chapter_count
        or outline.status == "insufficient_context"
        and outline.chapters
    ):
        raise ValueError("Outline chapters must match the requested count and status")
    for chapter in outline.chapters:
        for need in chapter.needs:
            if not set(need.supporting_shot_ids) <= set(known_ids):
                raise ValueError("Outline needs must reference supplied catalog shot IDs")
            if not query_terms(need.visual_query):
                raise ValueError("Visual needs must contain searchable terms")
    total = sum(c.duration_budget_seconds for c in outline.chapters)
    if not math.isfinite(total):
        raise ValueError("Chapter budget total must be finite")
    if outline.chapters:
        chapters = [
            c.model_copy(update={"duration_budget_seconds": duration * (c.duration_budget_seconds / total)})
            for c in outline.chapters
        ]
        if any(c.duration_budget_seconds <= 0 for c in chapters):
            raise ValueError("Normalized chapter budgets must stay positive")
        outline = outline.model_copy(update={"chapters": chapters})
    parts: list[dict[str, Any]] = []
    for chapter_index, chapter in enumerate(outline.chapters):
        for need_index, need in enumerate(chapter.needs):
            parts.append(
                dict(
                    part_index=len(parts),
                    chapter_index=chapter_index,
                    need_index=need_index,
                    chapter_purpose=chapter.purpose,
                    # Default motion stays out, so reports written before the field still match.
                    **need.model_dump(exclude={"motion"} if need.motion == "any" else set()),
                )
            )
    return outline, parts


def can_fill_distinct_parts(parts):
    """Check a complete distinct assignment without choosing the editorial order."""
    owners: dict[str, int] = {}

    def assign(position, seen):
        for sid in parts[position]["allowed_shot_ids"]:
            if sid in seen:
                continue
            seen.add(sid)
            if sid not in owners or assign(owners[sid], seen):
                owners[sid] = position
                return True
        return False

    return all(assign(i, set()) for i in range(len(parts)))


def confirmed_assembly_candidates(
    retrieved: dict[str, Any],
    parts: list[dict[str, Any]],
    known_ids: set[str],
    verdicts: tuple[str, ...] = ("confirmed",),
) -> tuple[dict[str, Any], list[list[str]], list[str]]:
    """Validate eligible IDs in canonical need order without mutating the report.

    :param verdicts: Image-check verdicts allowed into assembly; a draft widens this past ``confirmed``.
    """
    if len(parts) != len(retrieved["parts"]):
        raise ValueError("Candidate report changed the outline need count")
    pool = {h["shot_id"]: h for h in retrieved["retrieval_pool"]}
    confirmed = []
    for part, stored in zip(parts, retrieved["parts"]):
        if any(stored.get(k) != v for k, v in part.items()):
            raise ValueError("Candidate positions differ from the original chapter outline")
        confirmed_ids = [d["shot_id"] for d in stored["candidates"] if d["verdict"] == "confirmed"]
        # A draft may use pooled candidates of wider verdicts; unpooled ones have no evidence image.
        eligible = confirmed_ids + [
            d["shot_id"]
            for d in stored["candidates"]
            if d["verdict"] != "confirmed" and d["verdict"] in verdicts and d["shot_id"] in pool
        ]
        if set(confirmed_ids) != set(stored["verified_shot_ids"]) or any(
            sid not in pool or sid not in known_ids for sid in eligible
        ):
            raise ValueError("Only explicitly confirmed candidate IDs may enter assembly")
        confirmed.append(list(dict.fromkeys(eligible)))
    ids = list(dict.fromkeys(sid for group in confirmed for sid in group))
    return pool, confirmed, ids


def validate_assembly_selection(
    selection: AssemblyDecision, proposal_count: int, part_count: int
) -> Literal["assembled_untimed", "needs_revision"]:
    """Require a supplied complete choice or an explicit decline without filler."""
    if selection.status == "ready":
        if (
            selection.proposal_index is None
            or selection.proposal_index >= proposal_count
            or [r.part_index for r in selection.reasons] != list(range(part_count))
        ):
            raise ValueError("Selection must use a supplied proposal and explain every position exactly once")
        return "assembled_untimed"
    else:
        if selection.proposal_index is not None or selection.reasons:
            raise ValueError("Declined assembly must contain no selected proposal or reasons")
        return "needs_revision"


def timed_assembly_options(report: dict[str, Any], known_ids: set[str], duration: float) -> dict[str, Any]:
    """Validate canonical positions before budgets and return the unchanged timing options."""
    _, canonical_parts = validate_sequence_outline(
        json.dumps(dict(status="ready", summary=report["summary"], chapters=report["chapters"])),
        known_ids,
        duration,
        len(report["chapters"]),
    )
    if (
        report["target_duration"] != duration
        or len(canonical_parts) != len(report["shots"])
        or len(report["parts"]) != len(canonical_parts)
        or any(
            any(p.get(k) != v for k, v in canonical.items())
            for p, canonical in zip(report["parts"], canonical_parts)
        )
        or any(s.get("chapter_index") != p["chapter_index"] for s, p in zip(report["shots"], canonical_parts))
    ):
        raise ValueError(
            "Selected assembly must retain every chapter and ordered need at its target duration"
        )
    budgets = report["chapter_durations"]
    if (
        not isinstance(budgets, (list, tuple))
        or len(budgets) != len(report["chapters"])
        or any(type(b) not in (int, float) or not math.isfinite(b) or b <= 0 for b in budgets)
        or abs(math.fsum(budgets) - duration) > 1e-6
    ):
        raise ValueError("Selected chapter budgets must be positive and cover the target duration")
    return dict(
        chapter_indices=[p["chapter_index"] for p in canonical_parts],
        chapter_durations=budgets,
        min_hold=report["min_hold"],
    )
