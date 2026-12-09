"""Retrieve outline needs in bounded batches while preserving global chapter identity."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from clipflow.application.editing.attempts import answer_check
from clipflow.application.editing.cache import cached_catalog_request
from clipflow.application.editing.models import SequenceNeed
from clipflow.application.editing.validation import can_fill_distinct_parts, validate_sequence_outline
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock, read_evidence_image
from clipflow.catalog.encoder import LocalTextEncoder
from clipflow.catalog.search import hybrid_search
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.scenes import (
    SceneDescription,
    prepare_description_batch,
    prepare_search_verification,
)


POOL_LIMIT = 20  # Images per verification request.
# Live e1131344: three short shots with generic descriptions filled 6 of 13 needs and crowded out their shots.
MAX_NEEDS_PER_SHOT = 2


class _DispatchBudgetExhausted(RuntimeError):
    pass


def _observations(catalog, snapshot, minimum_shot_duration=0):
    rows: list[dict[str, Any]] = []
    for shot in snapshot["shots"]:
        capacity = shot["candidate"]["source_end"] - shot["candidate"]["source_start"]
        if capacity < minimum_shot_duration:
            continue
        record = next((r for r in catalog.descriptions_for(shot["shot_id"]) if r["status"] == "ready"), None)
        if record is not None:
            description = SceneDescription.model_validate(dict(scene_id=len(rows), **record["description"]))
            rows.append(
                dict(
                    shot_id=shot["shot_id"],
                    description_key=record["key"],
                    description=description.model_dump(exclude={"scene_id"}),
                    **({"available_duration": capacity} if minimum_shot_duration else {}),
                )
            )
    # ponytail: bounded text-only outline; larger catalogs need a summary/retrieval stage.
    if len(rows) > 100:
        raise ValueError("Retrieved preview currently supports at most 100 described scenes")
    return rows


def spread_hits(ranked: list, keep: int, cap: int = MAX_NEEDS_PER_SHOT) -> list:
    """Keep ``keep`` hits per need in rank order, letting one shot serve at most ``cap`` needs.

    Needs claim shots rank by rank, so a shot goes to the needs that rank it highest. A capped shot
    only loses rank: it still fills a need that has no other hit left.
    """
    uses, kept, waiting = Counter(), [[] for _ in ranked], [[] for _ in ranked]
    for rank in range(max(map(len, ranked), default=0)):
        for need, hits in enumerate(ranked):
            if rank < len(hits) and len(kept[need]) < keep:
                if uses[hits[rank]["shot_id"]] < cap:
                    kept[need].append(hits[rank])
                    uses[hits[rank]["shot_id"]] += 1
                else:
                    waiting[need].append(hits[rank])
    return [k + w[: keep - len(k)] for k, w in zip(kept, waiting)]


def prepare_retrieval_batch(
    catalog,
    snapshot,
    needs,
    encoder,
    root,
    minimum_shot_duration=0,
    shot_ids=None,
    known=frozenset(),
    hits_per_need=6,
    demote=None,
    neighbours=False,
):
    """Prepare ``hits_per_need`` hits per need and at most twenty validated source evidence assets.

    :param shot_ids: Optional shot scope applied inside search, before ranking.
    :param known: ``(visual_query, shot_id)`` pairs already decided; they take no image slot.
    :param demote: Optional shot_id -> 0..1 share passed to search; see ``hybrid_search``.
    :param neighbours: Rank each cited shot's uncited source neighbours right after it, and keep every
        hit's evidence: no image check follows, so the twenty-image cap does not apply.
    """
    ranked = [
        hybrid_search(
            catalog.connection,
            snapshot["analysis_id"],
            p.visual_query,
            encoder,
            limit=hits_per_need * 2,
            min_similarity=0.30,
            min_duration=minimum_shot_duration,
            shot_ids=shot_ids,
            demote=demote,
            motion=getattr(p, "motion", "any"),
        )
        for p in needs.parts
    ]
    # Eyes decide: the outline picked these shots from their image cards; text search only adds more.
    chosen = [
        [s for s in getattr(p, "supporting_shot_ids", None) or () if shot_ids is None or s in shot_ids]
        for p in needs.parts
    ]
    cited = [
        hybrid_search(
            catalog.connection, snapshot["analysis_id"], p.visual_query, encoder,
            limit=len(ids), min_similarity=-1.0, shot_ids=ids,
        )
        if ids else []
        for p, ids in zip(needs.parts, chosen)
    ]
    # Live 000d ch0: search hits came from anywhere and 6 cuts jumped back in time; a cited shot's source
    # neighbours continue the same moment, like stretching a range in VIVID.
    near = [[] for _ in needs.parts]
    if neighbours:
        order = sorted(
            (s for s in snapshot["shots"] if shot_ids is None or s["shot_id"] in shot_ids),
            key=lambda s: s["candidate"]["source_start"],
        )
        at = {s["shot_id"]: i for i, s in enumerate(order)}
        taken = {sid for ids in chosen for sid in ids}
        for k, (p, ids) in enumerate(zip(needs.parts, chosen)):
            side = list(dict.fromkeys(
                order[j]["shot_id"] for sid in ids if sid in at for j in (at[sid] - 1, at[sid] + 1)
                if 0 <= j < len(order) and order[j]["shot_id"] not in taken
            ))
            near[k] = hybrid_search(
                catalog.connection, snapshot["analysis_id"], p.visual_query, encoder,
                limit=len(side), min_similarity=-1.0, shot_ids=side,
            ) if side else []
    ranked = [
        c + n + [h for h in r if h["shot_id"] not in {x["shot_id"] for x in c + n}]
        for c, n, r in zip(cited, near, ranked)
    ]
    groups = [dict(query=p.visual_query, hits=hits) for p, hits in zip(needs.parts, spread_hits(ranked, hits_per_need))]
    pool: dict[str, dict[str, Any]] = {}
    for rank in range(hits_per_need):
        for group in groups:
            if rank < len(group["hits"]) and (neighbours or len(pool) < POOL_LIMIT):
                hit = group["hits"][rank]
                if (group["query"], hit["shot_id"]) not in known:
                    pool.setdefault(hit["shot_id"], hit)
    shots = {s["shot_id"]: s for s in snapshot["shots"]}
    cards: list[SceneCard] = []
    for sid, hit in pool.items():
        candidate = CandidateSegment.model_validate(shots[sid]["candidate"])
        evidence = hit["evidence"]
        image = read_evidence_image(root, evidence)
        if image is None or evidence["source_range"] != [candidate.source_start, candidate.source_end]:
            raise ValueError("Missing, corrupt or misaligned candidate evidence")
        prepare_description_batch(
            [candidate], [SceneCard(0, image, evidence["mime_type"])], [evidence["sample_times"]]
        )
        cards.append(SceneCard(len(cards), image, evidence["mime_type"]))
    return groups, pool, cards


def verify_search_pool(root, groups, pool, provider, known=frozenset()):
    """Verify only budgeted query-shot pairs; cache raw output before validation.

    :param known: ``(visual_query, shot_id)`` pairs already decided; they are not sent again.
    :raises ValueError: Missing/corrupt evidence or incomplete model decisions.
    """
    root = Path(root)
    shots = list(pool)
    indices = {sid: i for i, sid in enumerate(shots)}
    pairs = [
        (q, indices[h["shot_id"]])
        for q, g in enumerate(groups)
        for h in g["hits"]
        if h["shot_id"] in indices and (g["query"], h["shot_id"]) not in known
    ]
    if not pairs:
        return dict(decisions=[], model_dispatches=0, cache_hit=False, cache_key=None)
    scenes, cards = [], []
    for i, sid in enumerate(shots):
        hit = pool[sid]
        evidence = hit["evidence"]
        image = read_evidence_image(root, evidence)
        if image is None:
            raise ValueError("Verification evidence is missing or corrupt")
        scenes.append(
            dict(
                shot_id=sid,
                description_key=hit["description_key"],
                source_range=evidence["source_range"],
                sample_times=evidence["sample_times"],
            )
        )
        cards.append(SceneCard(i, image, evidence["mime_type"]))
    request = replace(
        prepare_search_verification([g["query"] for g in groups], scenes, cards, pairs),
        answer_check=answer_check(generic_verification_answer),
    )
    raw, metadata = cached_catalog_request(root, request, provider, "search-verifications")
    try:
        decisions, problem = _tolerant_decisions(raw, pairs)
    except ValueError as error:
        decisions, problem = None, f"The answer is not valid JSON for the schema: {error}"
    if decisions is None or len(pairs) - len(decisions) > REPAIR_MISSING_SHARE * len(pairs):
        # Live music3 ch0: one bad verification answer stopped a whole song; ask once more, naming the fault.
        raw = provider.generate(request, repair_hint=problem)
        metadata = dict(metadata, model_dispatches=metadata["model_dispatches"] + 1)
        decisions, problem = _tolerant_decisions(raw, pairs)
    return dict(
        decisions=[
            dict(
                query_index=d.query_index,
                shot_id=shots[d.scene_id],
                verdict=d.verdict,
                seen=d.seen,
                reason=d.reason,
                talking_mouth=d.talking_mouth,
                visible=d.visible,
            )
            for d in decisions.values()
        ],
        answer_problem=problem,
        **metadata,
    )


REPAIR_MISSING_SHARE = 0.25
REPEATED_TEXT_SCENES = 3


def generic_verification_answer(raw: str) -> None:
    """Raise when one seen or reason text stands in for several different scenes."""
    from clipflow.scenes.models import SearchVerification

    parsed = SearchVerification.model_validate_json(raw)
    scenes = defaultdict(set)
    for d in parsed.decisions:
        scenes[("seen", d.seen.casefold())].add(d.scene_id)
        scenes[("reason", d.reason.casefold())].add(d.scene_id)
    # Live 56da87ff: "Cannot confirm all requested details" covered 38 candidates.
    repeated = [(f, t, sorted(s)) for (f, t), s in scenes.items() if len(s) >= REPEATED_TEXT_SCENES]
    if repeated:
        raise ValueError("Each scene needs its own visible evidence: " + "; ".join(
            f"the same {f} '{t}' was given for scenes {ids}" for f, t, ids in repeated)
            + ". Look at each named scene again and write what its images show.")


def _tolerant_decisions(raw, pairs):
    """Keep the usable decisions of a slightly wrong verification answer.

    Repeats with one verdict collapse, conflicting repeats become uncertain, invented pairs are
    dropped and missing pairs stay unchecked, so later checks can retry them.

    :returns: Decisions by expected pair, and a description of what was wrong or ``None``.
    :raises ValueError: The answer does not match the response schema.
    """
    from clipflow.scenes.models import SearchVerification

    parsed = SearchVerification.model_validate_json(raw)
    expected = set(pairs)
    found, repeated, invented = {}, [], []
    for decision in parsed.decisions:
        key = (decision.query_index, decision.scene_id)
        if key not in expected:
            invented.append(key)
        elif key in found:
            repeated.append(key)
            if found[key].verdict != decision.verdict:
                found[key] = decision.model_copy(
                    update=dict(verdict="uncertain", reason="Repeated answers disagreed.")
                )
        else:
            found[key] = decision
    missing = [p for p in pairs if p not in found]
    faults = [
        f"{label} (query_index, scene_id) pairs: {items}"
        for label, items in (("Missing", missing), ("Repeated", repeated), ("Unrequested", invented))
        if items
    ]
    problem = ("Answer each supplied pair exactly once. " + "; ".join(faults) + ".") if faults else None
    return {p: found[p] for p in pairs if p in found}, problem


def _record_part_candidates(
    part: dict[str, Any],
    group: dict[str, Any],
    decisions: dict[tuple[int, str], dict[str, Any]],
    pool: dict[str, Any],
    batch_index: int,
    local: int,
) -> None:
    """Attach candidate statuses without invoking I/O.

    :param part: Updated in place; candidate and confirmation order is retained.
    """
    candidates = []
    cited = set(part.get("supporting_shot_ids") or ())
    for hit in group["hits"]:
        decision = decisions.get((local, hit["shot_id"]))
        verdict = decision["verdict"] if decision else "not_checked"
        reason = (
            decision["reason"]
            if decision
            else "Outside this batch image budget."
            if hit["shot_id"] not in pool
            else "Verification not performed."
        )
        if hit["shot_id"] in cited and verdict in ("rejected", "uncertain"):
            # Live cf04: 57 of 90 checks said "not the full requested action" and two voiced chapters
            # lost their lines. The outline chose this shot from its image card; the check only adds
            # where in the shot the subject is seen.
            verdict, reason = "confirmed", "Chosen by the outline from its image card. Check: " + reason
        candidates.append(
            dict(
                shot_id=hit["shot_id"],
                verdict=verdict,
                **({"seen": decision["seen"]} if decision and "seen" in decision else {}),
                reason=reason,
                source_start=hit["source_start"],
                source_end=hit["source_end"],
                semantic_similarity=hit.get("semantic_similarity"),
                **({"talking_mouth": decision["talking_mouth"]} if decision and "talking_mouth" in decision else {}),
                **({"visible": decision["visible"]} if decision and "visible" in decision else {}),
            )
        )
    confirmed = [d["shot_id"] for d in candidates if d["verdict"] == "confirmed"]
    states = {d["verdict"] for d in candidates}
    part.update(
        batch_index=batch_index,
        local_query_index=local,
        candidates=candidates,
        verified_shot_ids=confirmed,
        status="confirmed_candidates"
        if confirmed
        else "no_candidates"
        if not candidates
        else "unchecked"
        if "not_checked" in states
        else "uncertain"
        if "uncertain" in states
        else "no_confirmed_candidate",
    )


def talking_shot_ids(*reports) -> set:
    """Return shots any image check in these retrieval reports saw with a talking face."""
    found = set()
    for report in reports:
        parts = json.loads(Path(report).read_text(encoding="utf-8"))["parts"]
        found |= {c["shot_id"] for p in parts for c in p["candidates"] if c.get("talking_mouth") == "yes"}
    return found


def reject_talking_candidates(report, talking) -> dict:
    """Return a retrieval report whose confirmed ``talking`` shots are rejected, for an edit with no voice.

    The copy keeps ``retrieval_sha256`` of the original, so later stages prove what they came from.
    """
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    for part in data["parts"]:
        for c in part["candidates"]:
            if c["verdict"] == "confirmed" and c["shot_id"] in talking:
                c.update(verdict="rejected", reason="A face talks on screen, but no voice plays here. " + c["reason"])
        part["verified_shot_ids"] = [c["shot_id"] for c in part["candidates"] if c["verdict"] == "confirmed"]
    return dict(data, retrieval_sha256=hashlib.sha256(Path(report).read_bytes()).hexdigest())


def trust_outline_citations(report) -> dict:
    """Return an unchecked retrieval report whose needs keep only their own cited shots, as confirmed.

    Fast edits skip the image check: the outline chose these shots from their cards. Live c00e: the
    check confirmed 52 of 71 cited shots and code confirms the rest anyway. Cited shots missing from
    the retrieval pool have no evidence image and stay unconfirmed. The copy keeps ``retrieval_sha256``.
    """
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    pool = {h["shot_id"] for h in data["retrieval_pool"]}
    for part in data["parts"]:
        cited = set(part["supporting_shot_ids"]) & pool
        for c in part["candidates"]:
            if c["shot_id"] in cited:
                c.update(verdict="confirmed", reason="Chosen by the outline from its image card.")
        part["verified_shot_ids"] = [c["shot_id"] for c in part["candidates"] if c["verdict"] == "confirmed"]
        part["status"] = "confirmed_candidates" if part["verified_shot_ids"] else "no_confirmed_candidate"
    assignment = can_fill_distinct_parts([dict(allowed_shot_ids=p["verified_shot_ids"]) for p in data["parts"]])
    shared: dict[str, list[int]] = {}
    for part in data["parts"]:
        for sid in part["verified_shot_ids"]:
            shared.setdefault(sid, []).append(part["part_index"])
    return dict(
        data,
        status="candidates_ready" if assignment else "needs_revision",
        distinct_assignment_possible=assignment,
        shared_candidates={sid: indices for sid, indices in shared.items() if len(indices) > 1},
        retrieval_sha256=hashlib.sha256(Path(report).read_bytes()).hexdigest(),
    )


def retrieve_outline(
    outline_path,
    catalog_path,
    *,
    output_path,
    provider=None,
    encoder=None,
    batch_size=8,
    max_model_dispatches=0,
    known_decisions=None,
    hits_per_need=6,
    demote=None,
    neighbours=False,
):
    """Retrieve candidates, optionally checking images within a cache-miss budget.

    :param max_model_dispatches: Maximum fresh provider calls in this run; zero allows cache-only checks.
    :param hits_per_need: Search hits kept per need; image checks still see at most twenty per batch.
    :param known_decisions: Earlier verdicts by ``(visual_query, shot_id)`` for the same catalog
        analysis; those pairs are reused instead of checked again.
    :param demote: Optional shot_id -> 0..1 share that lowers search rank a little.
    :param neighbours: Without image checks, also offer each cited shot's source neighbours (fast edits).
    :returns: Retrieval status, not a selected or timed montage.
    """
    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= 12
        or type(max_model_dispatches) is not int
        or max_model_dispatches < 0
        or type(hits_per_need) is not int
        or not 1 <= hits_per_need <= 12
    ):
        raise ValueError("Use batch size 1–12, 1–12 hits per need and a nonnegative model dispatch budget")
    if provider is None and max_model_dispatches:
        raise ValueError("A positive dispatch budget requires an explicit verifier")
    path, database, output = (Path(p).resolve() for p in (outline_path, catalog_path, output_path))
    if (
        output in (path, database)
        or output.suffix.lower() != ".json"
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new JSON output separate from the outline and catalog")
    raw = path.read_bytes()
    original = json.loads(raw)
    if original.get("status") != "ready" or not original.get("chapters"):
        raise ValueError("Retrieval requires a ready hierarchical outline, not prepared context")
    duration = original["target_duration"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Outline target duration must be finite and positive")
    dispatches = 0
    known = dict(known_decisions or {})

    class BudgetedProvider:
        name = getattr(provider, "name", "")
        model = getattr(provider, "model", "")

        def generate(self, request, repair_hint=None):
            nonlocal dispatches
            if dispatches >= max_model_dispatches:
                raise _DispatchBudgetExhausted("Fresh visual-check dispatch budget exhausted")
            dispatches += 1
            return provider.generate(request, **({"repair_hint": repair_hint} if repair_hint else {}))

    with description_lock(database), SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(original["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != original["analysis_id"]:
            raise ValueError("Outline does not match the current indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != original["source_id"]:
            raise ValueError("Source changed since outline planning")
        scope = original.get("shot_scope")
        outline, parts = validate_sequence_outline(
            json.dumps({k: original[k] for k in ("status", "summary", "chapters")}),
            set(scope) if scope is not None else {s["shot_id"] for s in snapshot["shots"]},
            duration,
            len(original["chapters"]),
        )
        encoder = encoder or LocalTextEncoder()
        batches: list[dict[str, Any]] = []
        pool_all = {}

        def check(batch, top_up=False):
            # A plain holder: SequenceNeeds caps outlines at 8 needs, but a check batch may hold 12.
            needs = SimpleNamespace(parts=[
                SequenceNeed.model_validate(
                    {k: p[k] for k in ("purpose", "visual_query", "supporting_shot_ids")}
                    | dict(motion=p.get("motion", "any"))
                )
                for p in batch
            ])
            groups, pool, _ = prepare_retrieval_batch(
                catalog, snapshot, needs, encoder, database.parent, shot_ids=scope, known=set(known),
                hits_per_need=hits_per_need, demote=demote, neighbours=neighbours and provider is None,
            )
            pool_all.update(pool)
            decisions = {}
            audit = dict(model_dispatches=0, cache_hit=False, cache_key=None)
            batch_status = "unverified"
            if provider is not None:
                try:
                    checked = verify_search_pool(
                        database.parent, groups, pool, BudgetedProvider(), known=set(known)
                    )
                    decisions = {(d["query_index"], d["shot_id"]): d for d in checked["decisions"]}
                    for local, group in enumerate(groups):
                        for hit in group["hits"]:
                            prior = known.get((group["query"], hit["shot_id"]))
                            if prior is not None:
                                decisions.setdefault(
                                    (local, hit["shot_id"]),
                                    dict(prior, query_index=local, shot_id=hit["shot_id"]),
                                )
                                # Assembly needs the evidence of every confirmed shot, reused ones too.
                                pool_all.setdefault(hit["shot_id"], hit)
                    audit = {k: v for k, v in checked.items() if k != "decisions"}
                    batch_status = "checked"
                except _DispatchBudgetExhausted:
                    if top_up:
                        return  # Keep the earlier verdicts; the unchecked hits stay pending.
                    batch_status = "pending_budget"
            for local, (part, group) in enumerate(zip(batch, groups)):
                _record_part_candidates(part, group, decisions, pool, len(batches), local)
            batches.append(
                dict(
                    batch_index=len(batches),
                    part_indices=[p["part_index"] for p in batch],
                    local_to_global={str(i): p["part_index"] for i, p in enumerate(batch)},
                    status=batch_status,
                    image_shot_ids=list(pool),
                    **audit,
                    **(dict(top_up=True) if top_up else {}),
                )
            )

        for offset in range(0, len(parts), batch_size):
            check(parts[offset : offset + batch_size])
        if provider is not None:
            # The image cap can leave lower-ranked hits unchecked; check them only for needs with nothing confirmed.
            for part in parts:
                for c in part["candidates"]:
                    if c["verdict"] != "not_checked":
                        known[(part["visual_query"], c["shot_id"])] = dict(
                            verdict=c["verdict"],
                            reason=c["reason"],
                            **({"talking_mouth": c["talking_mouth"]} if "talking_mouth" in c else {}),
                            **({"visible": c["visible"]} if "visible" in c else {}),
                        )
            empty = [
                p
                for p in parts
                if not p["verified_shot_ids"] and any(c["verdict"] == "not_checked" for c in p["candidates"])
            ]
            for offset in range(0, len(empty), batch_size):
                check(empty[offset : offset + batch_size], top_up=True)
        pending = any(c["verdict"] == "not_checked" for p in parts for c in p["candidates"])
        uncertain = any(c["verdict"] == "uncertain" for p in parts for c in p["candidates"])
        assignment = (
            can_fill_distinct_parts([dict(allowed_shot_ids=p["verified_shot_ids"]) for p in parts])
            if provider is not None
            else None
        )
        status = (
            "retrieved_unverified"
            if provider is None
            else "verification_pending"
            if pending
            else "candidates_ready"
            if assignment
            else "needs_more_evidence"
            if uncertain
            else "needs_revision"
        )
        shared: dict[str, list[int]] = {}
        for part in parts:
            for sid in part["verified_shot_ids"]:
                shared.setdefault(sid, []).append(part["part_index"])
        if fingerprint_source(source) != original["source_id"] or path.read_bytes() != raw:
            raise ValueError("Source or outline changed during retrieval")
        report = dict(
            format=1,
            status=status,
            outline_sha256=hashlib.sha256(raw).hexdigest(),
            source_id=original["source_id"],
            analysis_id=original["analysis_id"],
            theme=original.get("theme", ""),
            target_duration=duration,
            summary=outline.summary,
            chapters=[c.model_dump() for c in outline.chapters],
            parts=parts,
            batches=batches,
            retrieval_pool=list(pool_all.values()),
            model_dispatches=dispatches,
            dispatch_budget=max_model_dispatches,
            distinct_assignment_possible=assignment,
            shared_candidates={sid: indices for sid, indices in shared.items() if len(indices) > 1},
            limitations=[
                "Candidates are not selected shots or a timed render plan.",
                "No candidates does not prove absence from undescribed or unretrieved footage.",
                "Distinct matching checks feasibility, not editorial quality or safe duration.",
            ],
        )
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return dict(
            status=status,
            output=str(output),
            parts=len(parts),
            batches=len(batches),
            model_dispatches=dispatches,
            distinct_assignment_possible=assignment,
        )
