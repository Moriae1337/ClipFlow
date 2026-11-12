"""Coordinate cached dialogue selection over explicitly selected transcripts."""

from copy import deepcopy
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from clipflow.application.editing.cache import cached_catalog_request
from clipflow.catalog import SourceCatalog
from clipflow.contracts.inference import StructuredModel
from clipflow.dialogue.preparation.validation import validate_transcript
from clipflow.dialogue.retrieval.context import full_transcript_window, get_context_window
from clipflow.dialogue.retrieval.lexical import (
    compile_keyword_query,
    merge_search_hits,
    normalize_transcript_ids,
    search_segments,
)
from clipflow.dialogue.retrieval.materialization import (
    materialize_retrieved_excerpts,
    validate_retrieved_sources,
)
from clipflow.dialogue.retrieval.planning import (
    prepare_informed_query_plan,
    prepare_query_plan,
    prepare_query_repair,
    validate_query_plan,
)
from clipflow.dialogue.retrieval.requests import prepare_retrieval_request, validate_retrieval_constraints
from clipflow.dialogue.speakers import SpeakerAttribution, transcript_digest, validate_attribution
from clipflow.dialogue.store import get_transcript, get_transcript_record


def _validated_speakers(
    raw: Optional[Mapping[str, dict]], originals: Mapping[str, tuple]
) -> Optional[dict[str, SpeakerAttribution]]:
    """Bind supplied voice evidence to loaded original revisions before any prompt uses it."""
    if not raw:
        return None
    return {
        tid: validate_attribution(raw[tid], originals[tid][1], originals[tid][0])
        for tid in raw
        if tid in originals
    }


def select_retrieved_dialogue(
    catalog_path: Path,
    transcript_ids: Sequence[str],
    keywords: Optional[str],
    brief: str,
    *,
    target_duration_seconds: float,
    voice_budget_seconds: float,
    provider: StructuredModel,
    cache_root: Path,
    check_cancelled: Optional[Callable[[], None]] = None,
    music_context: Optional[dict] = None,
    full_transcript: bool = True,
    speaker_attributions: Optional[Mapping[str, dict]] = None,
) -> dict:
    """Find and validate excerpt candidates without assembling an edit.

    :param provider: Caller-supplied provider; job budgeting remains caller-owned.
    :param full_transcript: Without keywords, supply whole transcripts that fit the evidence
        budget, or else plan keywords from transcript text that fits; False always plans blind.
    :param speaker_attributions: Optional raw voice evidence keyed by selected transcript id.
    :raises ValueError: Voice evidence for an unselected or changed transcript revision.
    """
    check = check_cancelled or (lambda: None)
    check()
    ids = normalize_transcript_ids(transcript_ids)
    validate_retrieval_constraints(brief, target_duration_seconds, voice_budget_seconds)
    if not Path(catalog_path).is_file() or Path(catalog_path).is_symlink():
        raise ValueError("Provide an existing regular catalog database")
    if speaker_attributions and not set(speaker_attributions) <= set(ids):
        raise ValueError("Speaker attribution must belong to a selected transcript revision")
    if keywords is not None:
        compile_keyword_query(keywords)
    elif len(ids) > 50:
        raise ValueError("Keyword planning supports 1–50 explicit transcript revisions")
    originals = {}
    query_inference = None
    query_mode = "manual"
    if keywords is None:
        metadata, texts = [], []
        with SourceCatalog(catalog_path) as catalog:
            for transcript_id in ids:
                check()
                source_id, analysis = get_transcript_record(catalog.connection, transcript_id)
                validate_transcript(analysis)
                if transcript_id != f"{source_id}:{transcript_digest(analysis)}":
                    raise ValueError("Original transcript revision changed")
                originals[transcript_id] = (source_id, analysis)
                metadata.append(dict(transcript_id=transcript_id, language=analysis.language))
                texts.append(
                    dict(
                        transcript_id=transcript_id,
                        language=analysis.language,
                        segments=[segment.text for segment in analysis.segments],
                    )
                )
            # Short sources: show every segment instead of guessing keywords blind.
            full = [full_transcript_window(catalog.connection, t) for t in ids] if full_transcript else []
        check()
        full_request = (
            prepare_retrieval_request(
                full,
                brief,
                target_duration_seconds=target_duration_seconds,
                voice_budget_seconds=voice_budget_seconds,
                music_context=music_context,
                transcripts=originals,
                speaker_attributions=_validated_speakers(speaker_attributions, originals),
            )
            if full
            else None
        )
        if full_request is not None and full_request.storyboard["evidence"]["status"] == "ready":
            return _select_from_request(
                full_request,
                originals,
                provider,
                cache_root,
                check,
                hit_count=0,
                queries=[],
                query_inference=None,
                evidence_mode="full_transcript",
            )
        # Mid-size sources: plan keywords from the transcript text; long ones still plan blind.
        plan_request = prepare_informed_query_plan(brief, texts) if full_transcript else None
        query_mode = "informed" if plan_request is not None else "blind"
        raw_plan, query_inference = cached_catalog_request(
            cache_root, plan_request or prepare_query_plan(brief, metadata), provider, "dialogue-query-plan"
        )
        check()
        plan = validate_query_plan(raw_plan)
        if plan.status == "needs_brief":
            return dict(
                status="needs_brief",
                excerpts=[],
                hit_count=0,
                explanation=plan.explanation,
                query_inference=query_inference,
                query_mode=query_mode,
            )
        queries = list(dict.fromkeys(plan.queries))
    else:
        queries = [keywords]

    with SourceCatalog(catalog_path) as catalog:
        batches = [search_segments(catalog.connection, ids, query) for query in queries]
        hits = merge_search_hits(batches)
        repair_sources = []
        # Only manual keywords are repaired: planned ones were already informed or cannot fit.
        repairable = not hits and query_mode == "manual"
        if repairable:
            for transcript_id in ids:
                check()
                source_id, analysis = get_transcript_record(catalog.connection, transcript_id)
                validate_transcript(analysis)
                if transcript_id != f"{source_id}:{transcript_digest(analysis)}":
                    raise ValueError("Original transcript revision changed")
                originals[transcript_id] = (source_id, analysis)
                repair_sources.append(
                    dict(
                        transcript_id=transcript_id,
                        language=analysis.language,
                        segments=[segment.text for segment in analysis.segments],
                    )
                )

    recovery = {}
    if repairable:
        recovery = dict(original_queries=list(queries), query_repair=dict(status="evidence_too_large"))
        repair_request = prepare_query_repair(brief, queries, repair_sources)
        check()
        if repair_request is not None:
            raw_plan, repair_inference = cached_catalog_request(
                cache_root, repair_request, provider, "dialogue-query-plan"
            )
            check()
            repair_plan = validate_query_plan(raw_plan)
            recovery["query_repair"] = dict(
                status=repair_plan.status,
                explanation=repair_plan.explanation,
                inference=repair_inference,
            )
            if repair_plan.status == "ready":
                queries = list(dict.fromkeys(repair_plan.queries))
                with SourceCatalog(catalog_path) as catalog:
                    batches = [search_segments(catalog.connection, ids, query) for query in queries]
                    hits = merge_search_hits(batches)

    with SourceCatalog(catalog_path) as catalog:
        windows = [
            get_context_window(catalog.connection, h["transcript_id"], h["segment_index"]) for h in hits
        ]
        source_ids = {hit["transcript_id"]: hit["source_id"] for hit in hits}
        for window in windows:
            transcript_id = window["transcript_id"]
            if transcript_id not in originals:
                check()
                loaded_analysis = get_transcript(catalog.connection, transcript_id)
                if loaded_analysis is None:
                    raise ValueError("Original transcript revision is missing")
                validate_transcript(loaded_analysis)
                if transcript_id != f"{source_ids[transcript_id]}:{transcript_digest(loaded_analysis)}":
                    raise ValueError("Original transcript revision changed")
                originals[transcript_id] = (source_ids[transcript_id], loaded_analysis)

        request = prepare_retrieval_request(
            windows,
            brief,
            target_duration_seconds=target_duration_seconds,
            voice_budget_seconds=voice_budget_seconds,
            music_context=music_context,
            transcripts=originals,
            speaker_attributions=_validated_speakers(speaker_attributions, originals),
        )
        if request is None:
            return dict(
                status="no_hits" if not hits else "evidence_too_large",
                excerpts=[],
                hit_count=len(hits),
                queries=queries,
                query_inference=query_inference,
                query_mode=query_mode,
                **recovery,
            )

    return _select_from_request(
        request,
        originals,
        provider,
        cache_root,
        check,
        hit_count=len(hits),
        queries=queries,
        query_inference=query_inference,
        query_mode=query_mode,
        **recovery,
    )


def _select_from_request(request, originals, provider, cache_root, check, **report) -> dict:
    """Dispatch one validated evidence request and materialize its original excerpts."""
    check()
    validate_retrieved_sources(request, originals)
    raw, inference = cached_catalog_request(
        cache_root, deepcopy(request), provider, "dialogue-retrieved-moments"
    )
    check()
    excerpts = materialize_retrieved_excerpts(request, raw, originals)
    check()
    return dict(
        status="candidates_ready" if excerpts else "insufficient_context",
        excerpts=excerpts,
        evidence=request.storyboard["evidence"],
        inference=inference,
        **report,
    )
