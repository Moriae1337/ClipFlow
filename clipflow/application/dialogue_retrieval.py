"""Coordinate cached dialogue selection over explicitly selected transcripts."""

from copy import deepcopy
from pathlib import Path
from typing import Callable, Optional, Sequence

from clipflow.application.catalog.cache import cached_catalog_request
from clipflow.catalog import SourceCatalog
from clipflow.contracts.inference import StructuredModel
from clipflow.dialogue.preparation.validation import validate_transcript
from clipflow.dialogue.retrieval.context import get_context_window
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
from clipflow.dialogue.retrieval.planning import prepare_query_plan, validate_query_plan
from clipflow.dialogue.retrieval.requests import prepare_retrieval_request, validate_retrieval_constraints
from clipflow.dialogue.speakers import transcript_digest
from clipflow.dialogue.storage.store import get_transcript, get_transcript_record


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
) -> dict:
    """Find and validate excerpt candidates without assembling an edit.

    :param provider: Caller-supplied provider; job budgeting remains caller-owned.
    """
    check = check_cancelled or (lambda: None)
    check()
    ids = normalize_transcript_ids(transcript_ids)
    validate_retrieval_constraints(brief, target_duration_seconds, voice_budget_seconds)
    if not Path(catalog_path).is_file() or Path(catalog_path).is_symlink():
        raise ValueError("Provide an existing regular catalog database")
    if keywords is not None:
        compile_keyword_query(keywords)
    elif len(ids) > 50:
        raise ValueError("Keyword planning supports 1–50 explicit transcript revisions")
    originals = {}
    query_inference = None
    if keywords is None:
        metadata = []
        with SourceCatalog(catalog_path) as catalog:
            for transcript_id in ids:
                check()
                source_id, analysis = get_transcript_record(catalog.connection, transcript_id)
                validate_transcript(analysis)
                if transcript_id != f"{source_id}:{transcript_digest(analysis)}":
                    raise ValueError("Original transcript revision changed")
                originals[transcript_id] = (source_id, analysis)
                metadata.append(dict(transcript_id=transcript_id, language=analysis.language))
        check()
        raw_plan, query_inference = cached_catalog_request(
            cache_root, prepare_query_plan(brief, metadata), provider, "dialogue-query-plan"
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
            )
        queries = list(dict.fromkeys(plan.queries))
    else:
        queries = [keywords]

    with SourceCatalog(catalog_path) as catalog:
        batches = [search_segments(catalog.connection, ids, query) for query in queries]
        hits = merge_search_hits(batches)
        windows = [
            get_context_window(catalog.connection, h["transcript_id"], h["segment_index"]) for h in hits
        ]
        request = prepare_retrieval_request(
            windows,
            brief,
            target_duration_seconds=target_duration_seconds,
            voice_budget_seconds=voice_budget_seconds,
            music_context=music_context,
        )
        if request is None:
            return dict(
                status="no_hits" if not hits else "evidence_too_large",
                excerpts=[],
                hit_count=len(hits),
                queries=queries,
                query_inference=query_inference,
            )

        source_ids = {hit["transcript_id"]: hit["source_id"] for hit in hits}
        for window in request.storyboard["evidence"]["windows"]:
            transcript_id = window["transcript_id"]
            if transcript_id not in originals:
                check()
                loaded_analysis = get_transcript(catalog.connection, transcript_id)
                if loaded_analysis is None:
                    raise ValueError("Original transcript revision is missing")
                originals[transcript_id] = (source_ids[transcript_id], loaded_analysis)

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
        hit_count=len(hits),
        evidence=request.storyboard["evidence"],
        inference=inference,
        queries=queries,
        query_inference=query_inference,
    )
