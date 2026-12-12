"""Pure source-reference and distinct-assignment checks for catalog outlines."""

import json
import math
from typing import Any, Literal

from clipflow.application.editing.models import AssemblyDecision, SequenceOutline

# Context shots set the scene; most of the edit must show what the brief asks for.
MAX_CONTEXT_SHARE = 1 / 3


class MissingFocus(ValueError):
    """A fresh ready outline names no focus."""


def validate_sequence_outline(raw, known_ids, duration, chapter_count, require_focus=False):
    """Validate evidence references and normalize positive budgets without dropping chapters.

    :param require_focus: A fresh model answer must name its focus; stored reports may lack one.
    """
    from clipflow.catalog.search import query_terms

    outline = SequenceOutline.model_validate_json(raw)
    if (
        outline.status == "ready"
        and len(outline.chapters) != chapter_count
        or outline.status == "insufficient_context"
        and outline.chapters
    ):
        raise ValueError("Outline chapters must match the requested count and status")
    if require_focus and outline.status == "ready" and not outline.focus:
        raise MissingFocus("A ready outline must name its focus: who or what the brief is about")
    for chapter in outline.chapters:
        for need in chapter.needs:
            if not set(need.supporting_shot_ids) <= set(known_ids):
                raise ValueError("Outline needs must reference supplied catalog shot IDs")
            if not query_terms(need.visual_query):
                raise ValueError("Visual needs must contain searchable terms")
    focus_terms = {t.lower() for f in outline.focus for t in query_terms(f)}
    if focus_terms:
        needs = [n for c in outline.chapters for n in c.needs]
        for i, need in enumerate(needs):
            if not need.context and not focus_terms & {t.lower() for t in query_terms(need.visual_query)}:
                raise ValueError(
                    f"Part {i}: visual_query names no focus ({', '.join(outline.focus)}); "
                    "show the focus or mark the need context"
                )
        if sum(n.context for n in needs) > len(needs) * MAX_CONTEXT_SHARE:
            raise ValueError("Most needs must show the focus; keep context needs few")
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
                    # Default motion and context stay out, so reports written before them still match.
                    **need.model_dump(exclude={k for k, default in (("motion", "any"), ("context", False))
                                               if getattr(need, k) == default}),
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
    speeds = report.get("speeds")
    if speeds is not None and (
        not isinstance(speeds, list) or len(speeds) != len(canonical_parts)
        or any(type(s) not in (int, float) or not math.isfinite(s) or s <= 0 for s in speeds)
    ):
        raise ValueError("Playback speeds must give one finite positive multiplier per shot")
    return dict(
        **({"speeds": speeds} if speeds is not None else {}),
        chapter_indices=[p["chapter_index"] for p in canonical_parts],
        chapter_durations=budgets,
        min_hold=report["min_hold"],
        # Only an agent cut that ends the edit carries one; older assemblies time as before.
        **({"final_hold": report["final_hold"]} if report.get("final_hold") is not None else {}),
        # The agent's wished holds per shot; assemblies without them time on even shares.
        **({"holds": report["holds"]} if report.get("holds") is not None else {}),
    )
