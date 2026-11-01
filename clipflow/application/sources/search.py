"""Prepare bounded search reports with optional visual checks and source coverage."""

from pathlib import Path
from typing import Any

from clipflow.application.catalog.retrieval.verification import verify_search_pool
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.adapters.local_encoder import LocalTextEncoder
from clipflow.catalog.cache import read_evidence_image
from clipflow.catalog.retrieval.lexical import query_terms, search_descriptions
from clipflow.catalog.retrieval.semantic import hybrid_search, semantic_search
from clipflow.catalog.reviews import export_description_review
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.scenes import SceneDescription, prepare_description_batch


def search_source(
    video_path,
    catalog_path,
    queries,
    *,
    output_path,
    limit=6,
    recipe_id=None,
    min_duration=0,
    max_results=30,
    rebuild_index=False,
    search_mode="lexical",
    min_similarity=0.30,
    encoder=None,
    verification_provider=None,
):
    """Export retrieved evidence, optionally retaining only visually confirmed results."""
    if not isinstance(queries, (list, tuple)) or not 1 <= len(queries) <= 8:
        raise ValueError("Supply 1–8 plain-text queries")
    for query in queries:
        query_terms(query)
    if search_mode not in ("lexical", "semantic", "hybrid"):
        raise ValueError("Unknown search mode")
    if type(max_results) is not int or not 1 <= max_results <= 30:
        raise ValueError("Combined image budget must be 1–30")
    source, database, output = (Path(p).resolve() for p in (video_path, catalog_path, output_path))
    review = output.with_suffix(".html")
    if source == database or output.suffix.lower() != ".json":
        raise ValueError("Use a separate catalog and JSON search output")
    if any(p in (source, database) or p.exists() or p.is_symlink() for p in (output, review)):
        raise ValueError("Output exists or would overwrite source/catalog; choose a new output")
    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_analysis(fingerprint_source(source), SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError("Run index-source for this source before searching")
        if rebuild_index:
            catalog.rebuild_search_index()
        shots = snapshot["shots"]
        known = {s["shot_id"]: i for i, s in enumerate(shots)}
        ready_ids = {
            s["shot_id"]
            for s in shots
            if any(
                r["status"] == "ready" and (recipe_id is None or r["key"][1] == recipe_id)
                for r in catalog.descriptions_for(s["shot_id"])
            )
        }
        if search_mode != "lexical":
            encoder = encoder or LocalTextEncoder()
        groups = []
        for query in queries:
            options = dict(limit=limit, recipe_id=recipe_id, min_duration=min_duration)
            if search_mode == "lexical":
                hits = search_descriptions(catalog.connection, snapshot["analysis_id"], query, **options)
            else:
                retrieve = semantic_search if search_mode == "semantic" else hybrid_search
                hits = retrieve(
                    catalog.connection,
                    snapshot["analysis_id"],
                    query,
                    encoder,
                    min_similarity=min_similarity,
                    **options,
                )
            groups.append({"query": query, "terms": query_terms(query), "hits": hits})
        pool: dict[str, dict[str, Any]] = {}
        # Round-robin preserves separate needs under the shared image budget.
        for rank in range(limit):
            for group in groups:
                if rank < len(group["hits"]) and len(pool) < max_results:
                    hit = group["hits"][rank]
                    pool.setdefault(hit["shot_id"], dict(hit))
        records = []
        for hit in pool.values():
            index = known[hit["shot_id"]]
            candidate = CandidateSegment.model_validate(shots[index]["candidate"])
            description = SceneDescription.model_validate({**hit["description"], "scene_id": index})
            evidence = hit["evidence"]
            image = read_evidence_image(database.parent, evidence)
            if image is None or evidence["source_range"] != [candidate.source_start, candidate.source_end]:
                raise ValueError("Search result evidence is missing, corrupt or misaligned")
            prepare_description_batch(
                [candidate], [SceneCard(0, image, evidence["mime_type"])], [evidence["sample_times"]]
            )
            hit["neighbors"] = [
                {
                    "shot_id": shots[i]["shot_id"],
                    "source_start": shots[i]["candidate"]["source_start"],
                    "source_end": shots[i]["candidate"]["source_end"],
                    "described": shots[i]["shot_id"] in ready_ids,
                }
                for i in (index - 1, index + 1)
                if 0 <= i < len(shots)
            ]
            hit["matched_queries"] = [
                g["query"] for g in groups if any(h["shot_id"] == hit["shot_id"] for h in g["hits"])
            ]
            records.append(
                {
                    "key": hit["description_key"],
                    "evidence": evidence,
                    "status": "ready",
                    "error": None,
                    "description": {
                        "matched_queries": hit["matched_queries"],
                        "retrieval": search_mode,
                        "rank": hit["rank"],
                        "semantic_similarity": hit.get("semantic_similarity"),
                        "source_neighbors_context_only": hit["neighbors"],
                        **description.model_dump(exclude={"scene_id"}),
                    },
                }
            )
        verification = None
        selected = list(pool.values())
        if verification_provider is not None:
            if fingerprint_source(source) != snapshot["source_id"]:
                raise ValueError("Source changed before visual verification")
            verification = verify_search_pool(database.parent, groups, pool, verification_provider)
            decisions = {(d["query_index"], d["shot_id"]): d for d in verification["decisions"]}
            confirmed: set[str] = set()
            for q, group in enumerate(groups):
                group["hits"] = [
                    dict(
                        hit,
                        visual_verification=decisions.get(
                            (q, hit["shot_id"]),
                            {"verdict": "not_checked", "reason": "Outside the shared image budget."},
                        ),
                    )
                    for hit in group["hits"]
                ]
                group["verified_hits"] = [
                    h for h in group["hits"] if h["visual_verification"]["verdict"] == "confirmed"
                ]
                confirmed.update(h["shot_id"] for h in group["verified_hits"])
                verdicts = {h["visual_verification"]["verdict"] for h in group["hits"]}
                group["verification_status"] = (
                    "confirmed_candidates"
                    if group["verified_hits"]
                    else "incomplete_evidence"
                    if verdicts.intersection({"uncertain", "not_checked"})
                    else "no_confirmed_candidate"
                )
            selected = [
                dict(
                    hit,
                    matched_queries=[
                        g["query"] for g in groups if any(h["shot_id"] == sid for h in g["verified_hits"])
                    ],
                )
                for sid, hit in pool.items()
                if sid in confirmed
            ]
            for record, hit in zip(records, pool.values()):
                record["description"]["visual_checks"] = [
                    dict(query=groups[d["query_index"]]["query"], verdict=d["verdict"], reason=d["reason"])
                    for d in verification["decisions"]
                    if d["shot_id"] == hit["shot_id"]
                ]
        if fingerprint_source(source) != snapshot["source_id"]:
            raise ValueError("Source changed during search")
        for group in groups:
            group["pool_included"] = [h["shot_id"] for h in group["hits"] if h["shot_id"] in pool]
        all_hits = {h["shot_id"] for group in groups for h in group["hits"]}
        report = {
            "format": 1,
            "source_id": snapshot["source_id"],
            "analysis_id": snapshot["analysis_id"],
            "recipe_id": recipe_id,
            "search_mode": search_mode,
            "embedding_model": encoder.identity if search_mode != "lexical" else None,
            "min_similarity": min_similarity if search_mode != "lexical" else None,
            "coverage": {
                "total_shots": len(shots),
                "ready_shots": len(ready_ids),
                "undescribed_shots": len(shots) - len(ready_ids),
            },
            "queries": groups,
            "results": selected,
            **(
                {"visual_verification": verification, "retrieval_results": list(pool.values())}
                if verification is not None
                else {}
            ),
            "budget_truncated": len(all_hits) > len(pool),
            "raw_min_duration": min_duration,
            "limitations": [
                "Text-based candidates; similarity does not establish character identity or visual truth.",
                "No match is not proof of absence, especially in undescribed footage.",
                "Raw candidate duration is not inspected safe-span capacity; neighbors are context only.",
            ],
            "index_check": catalog.check_search_index() if rebuild_index else None,
        }
        counts = "; ".join(
            f"{g['query']}: {len(g['hits'])} hits, {len(g['pool_included'])} in image pool" for g in groups
        )
        verification_note = (
            f" Visually confirmed: {len(selected)}/{len(pool)} cards. "
            "Rejected and uncertain cards remain below for audit; only confirmed pairs enter results."
            if verification is not None
            else ""
        )
        export_description_review(
            snapshot,
            records,
            database.parent,
            review,
            title="Catalog search review",
            note=counts
            + verification_note
            + f". Ready: {len(ready_ids)}/{len(shots)}. "
            + " ".join(report["limitations"]),
            overwrite=False,
        )
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return {
            "status": "success",
            "selected": len(selected),
            "output": output,
            "review": review,
            **(
                {
                    "model_dispatches": verification["model_dispatches"],
                    "verification_cache_hit": verification["cache_hit"],
                }
                if verification is not None
                else {}
            ),
            "ready_shots": len(ready_ids),
            "undescribed_shots": len(shots) - len(ready_ids),
        }
