"""Retrieve outline needs in bounded batches while preserving global chapter identity."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from clipflow.application.catalog.models import SequenceNeed, SequenceNeeds
from clipflow.application.catalog.retrieval.evidence import prepare_retrieval_batch
from clipflow.application.catalog.retrieval.verification import verify_search_pool
from clipflow.application.catalog.validation import can_fill_distinct_parts, validate_sequence_outline
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.adapters.local_encoder import LocalTextEncoder
from clipflow.catalog.cache import description_lock
from clipflow.infrastructure.json_io import write_json_atomic


class _DispatchBudgetExhausted(RuntimeError):
    pass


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
        candidates.append(
            dict(
                shot_id=hit["shot_id"],
                verdict=verdict,
                reason=reason,
                source_start=hit["source_start"],
                source_end=hit["source_end"],
                semantic_similarity=hit.get("semantic_similarity"),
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


def retrieve_outline(
    outline_path,
    catalog_path,
    *,
    output_path,
    provider=None,
    encoder=None,
    batch_size=8,
    max_model_dispatches=0,
):
    """Retrieve candidates, optionally checking images within a cache-miss budget.

    :param max_model_dispatches: Maximum fresh provider calls in this run; zero allows cache-only checks.
    :returns: Retrieval status, not a selected or timed montage.
    """
    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= 8
        or type(max_model_dispatches) is not int
        or max_model_dispatches < 0
    ):
        raise ValueError("Use batch size 1–8 and a nonnegative model dispatch budget")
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

    class BudgetedProvider:
        name = getattr(provider, "name", "")
        model = getattr(provider, "model", "")

        def generate(self, request):
            nonlocal dispatches
            if dispatches >= max_model_dispatches:
                raise _DispatchBudgetExhausted("Fresh visual-check dispatch budget exhausted")
            dispatches += 1
            return provider.generate(request)

    with description_lock(database), SourceCatalog(database) as catalog:
        snapshot = catalog.get_analysis(original["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != original["analysis_id"]:
            raise ValueError("Outline does not match the current indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != original["source_id"]:
            raise ValueError("Source changed since outline planning")
        outline, parts = validate_sequence_outline(
            json.dumps({k: original[k] for k in ("status", "summary", "chapters")}),
            {s["shot_id"] for s in snapshot["shots"]},
            duration,
            len(original["chapters"]),
        )
        encoder = encoder or LocalTextEncoder()
        batches: list[dict[str, Any]] = []
        pool_all = {}
        for offset in range(0, len(parts), batch_size):
            batch = parts[offset : offset + batch_size]
            needs = SequenceNeeds(
                status="ready",
                summary=outline.summary,
                parts=[
                    SequenceNeed.model_validate(
                        {k: p[k] for k in ("purpose", "visual_query", "supporting_shot_ids")}
                    )
                    for p in batch
                ],
            )
            groups, pool, _ = prepare_retrieval_batch(catalog, snapshot, needs, encoder, database.parent)
            pool_all.update(pool)
            decisions = {}
            audit = dict(model_dispatches=0, cache_hit=False, cache_key=None)
            batch_status = "unverified"
            if provider is not None:
                try:
                    checked = verify_search_pool(database.parent, groups, pool, BudgetedProvider())
                    decisions = {(d["query_index"], d["shot_id"]): d for d in checked["decisions"]}
                    audit = {k: v for k, v in checked.items() if k != "decisions"}
                    batch_status = "checked"
                except _DispatchBudgetExhausted:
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
                )
            )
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
