"""Prepare safe chapter assignments and optionally select one with whole-outline context."""

import hashlib
import json
import math
from pathlib import Path
from typing import cast

from clipflow.application.catalog.cache import cached_catalog_request
from clipflow.application.catalog.models import AssemblyDecision
from clipflow.application.catalog.prompts import ASSEMBLY_PROMPT
from clipflow.application.catalog.validation import (
    confirmed_assembly_candidates,
    validate_assembly_selection,
    validate_sequence_outline,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock, read_evidence_image
from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning import prepare_assembly_proposals
from clipflow.scenes import inspect_visual_sources, prepare_description_batch


class _SelectionBudgetExhausted(RuntimeError):
    pass


def assemble_outline(
    retrieval_path,
    catalog_path,
    *,
    output_path,
    provider=None,
    max_model_dispatches=0,
    min_hold=0.8,
    fps=30,
    max_nodes=20000,
):
    """Prepare complete safe assignments; default operation makes no provider requests."""
    if (
        type(max_model_dispatches) is not int
        or not 0 <= max_model_dispatches <= 1
        or type(fps) is not int
        or fps <= 0
        or type(min_hold) not in (int, float)
        or not math.isfinite(min_hold)
        or min_hold <= 0
        or type(max_nodes) is not int
        or max_nodes < 1
    ):
        raise ValueError("Use a 0–1 selection dispatch budget, positive frame rate and minimum hold")
    if provider is None and max_model_dispatches:
        raise ValueError("Selection dispatch requires an explicit provider")
    path, database, output = (Path(p).resolve() for p in (retrieval_path, catalog_path, output_path))
    if (
        output in (path, database)
        or output.suffix.lower() != ".json"
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new JSON output separate from retrieval and catalog")
    raw = path.read_bytes()
    retrieved = json.loads(raw)
    if not retrieved.get("parts") or not retrieved.get("chapters") or "retrieval_pool" not in retrieved:
        raise ValueError("Assembly requires a chapter candidate report")
    duration = retrieved["target_duration"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Target duration must be finite and positive")
    dispatches = 0

    class BudgetedProvider:
        name = getattr(provider, "name", "")
        model = getattr(provider, "model", "")

        def generate(self, request):
            nonlocal dispatches
            if dispatches >= max_model_dispatches:
                raise _SelectionBudgetExhausted("No fresh selection dispatch is allowed")
            dispatches += 1
            return provider.generate(request)

    with description_lock(database), SourceCatalog(database) as catalog:
        snapshot = catalog.get_analysis(retrieved["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != retrieved["analysis_id"]:
            raise ValueError("Candidate report does not match the indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != retrieved["source_id"]:
            raise ValueError("Source changed since retrieval")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        outline, parts = validate_sequence_outline(
            json.dumps(dict(status="ready", summary=retrieved["summary"], chapters=retrieved["chapters"])),
            set(by_id),
            duration,
            len(retrieved["chapters"]),
        )
        pool, confirmed, ids = confirmed_assembly_candidates(retrieved, parts, set(by_id))
        candidates = []
        metadata = {}
        for sid in ids:
            hit = pool[sid]
            record = catalog.get_description(hit["description_key"])
            candidate = CandidateSegment.model_validate(by_id[sid]["candidate"])
            if (
                record is None
                or record["status"] != "ready"
                or record["key"][0] != sid
                or record["evidence"] != hit["evidence"]
                or record["evidence"]["source_range"] != [candidate.source_start, candidate.source_end]
            ):
                raise ValueError("Confirmed candidate evidence is missing, corrupt or misaligned")
            image = read_evidence_image(database.parent, record["evidence"])
            if image is None:
                raise ValueError("Confirmed candidate image is missing or corrupt")
            prepare_description_batch(
                [candidate],
                [SceneCard(0, image, record["evidence"]["mime_type"])],
                [record["evidence"]["sample_times"]],
            )
            candidates.append(candidate)
            metadata[sid] = dict(
                shot_id=sid,
                description_key=record["key"],
                evidence=record["evidence"],
                description=record["description"],
                source_start=candidate.source_start,
                source_end=candidate.source_end,
            )
        safe = (
            inspect_visual_sources(list(range(len(candidates))), candidates, scene_workers=1)
            if candidates
            else {}
        )
        capacity = {
            sid: max((b - a - 1 / fps for a, b in safe[str(i)]), default=0) for i, sid in enumerate(ids)
        }
        options = [
            [dict(shot_id=sid, capacity=max(0, capacity[sid])) for sid in group] for group in confirmed
        ]
        search = prepare_assembly_proposals(
            options,
            [p["chapter_index"] for p in parts],
            [c.duration_budget_seconds for c in outline.chapters],
            duration=duration,
            min_hold=min_hold,
            max_nodes=max_nodes,
        )
        status = "assembly_prepared" if search["proposals"] else search["status"]
        audit = None
        selection = None
        if provider is not None and search["proposals"]:
            request = ModelRequest(
                ASSEMBLY_PROMPT,
                dict(
                    theme=retrieved.get("theme", ""),
                    summary=outline.summary,
                    target_duration=duration,
                    chapters=[c.model_dump() for c in outline.chapters],
                    parts=parts,
                    candidates=[
                        dict(shot_id=sid, description=metadata[sid]["description"], capacity=capacity[sid])
                        for sid in ids
                    ],
                    proposals=search["proposals"],
                ),
                [],
                AssemblyDecision,
            )
            try:
                response, audit = cached_catalog_request(
                    database.parent, request, BudgetedProvider(), "chapter-assembly"
                )
                selection = AssemblyDecision.model_validate_json(response)
                status = validate_assembly_selection(selection, len(search["proposals"]), len(parts))
            except _SelectionBudgetExhausted:
                status = "selection_pending"
        report = dict(
            search,
            format=1,
            status=status,
            retrieval_sha256=hashlib.sha256(raw).hexdigest(),
            source_id=retrieved["source_id"],
            analysis_id=retrieved["analysis_id"],
            theme=retrieved.get("theme", ""),
            target_duration=duration,
            summary=outline.summary,
            chapters=[c.model_dump() for c in outline.chapters],
            parts=[
                dict(p, allowed_shot_ids=[sid for sid in confirmed[i] if capacity[sid] >= min_hold])
                for i, p in enumerate(parts)
            ],
            model_dispatches=dispatches,
            fps=fps,
            safe_spans={sid: safe[str(i)] for i, sid in enumerate(ids)},
            candidates=list(metadata.values()),
            selection_audit=audit,
            limitations=[
                "Capacity-feasible assembly is not a musical timeline or render plan.",
                "Search explores a bounded proposal set, not a guaranteed artistic optimum.",
                "Trimmed subranges have not been reverified for action coverage.",
            ],
        )
        if selection is not None:
            report["editorial_summary"] = selection.summary
        if status == "assembled_untimed":
            selected_decision = cast(AssemblyDecision, selection)
            chosen = search["proposals"][selected_decision.proposal_index]
            report["chapter_durations"] = chosen["chapter_durations"]
            report["shots"] = [
                dict(
                    metadata[sid],
                    **reason.model_dump(),
                    chapter_index=parts[i]["chapter_index"],
                    safe_capacity=capacity[sid],
                )
                for i, (sid, reason) in enumerate(zip(chosen["shot_ids"], selected_decision.reasons))
            ]
        if fingerprint_source(source) != retrieved["source_id"] or path.read_bytes() != raw:
            raise ValueError("Source or candidate report changed during assembly")
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return dict(
            status=status,
            output=str(output),
            proposals=len(search["proposals"]),
            selected=len(report.get("shots", [])),
            model_dispatches=dispatches,
        )
