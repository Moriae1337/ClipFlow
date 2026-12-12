"""Describe indexed source evidence in bounded, durably resumable batches."""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock, read_evidence_image, save_evidence_image
from clipflow.catalog.description_jobs import prepare_additional_job
from clipflow.catalog.reviews import export_description_review
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.scenes import (
    create_description_cards,
    parse_description_batch,
    prepare_description_batch,
    source_description_recipe,
)
from clipflow.scenes.settings import DESCRIPTION_FRAME_LIMIT
from clipflow.tracing import annotate_trace, span, submit_with_trace

logger = logging.getLogger(__name__)


def _snapshot(catalog, source):
    digest = fingerprint_source(source)
    snapshot = catalog.get_source_analysis(digest, SOURCE_ANALYSIS_VERSION)
    if snapshot is None:
        raise ValueError("Run index-source for this source before describing it")
    return snapshot


def _review_destination(source, database, requested):
    """Validate an explicit review destination before any expensive work."""
    if requested is None:
        return None
    output = Path(requested).resolve()
    if output in (source, database) or output.suffix.lower() not in (".html", ".htm"):
        raise ValueError("The review destination must be an HTML file separate from source and catalog")
    return output


def _reusable_evidence(shot, record, root):
    """Reuse an asset only with source-aligned sampling metadata."""
    try:
        evidence = record["evidence"]
        candidate = CandidateSegment.model_validate(shot["candidate"])
        if evidence["source_range"] != [candidate.source_start, candidate.source_end]:
            return False
        image = read_evidence_image(root, evidence)
        if image is None:
            return False
        prepare_description_batch(
            [candidate], [SceneCard(0, image, evidence["mime_type"])], [evidence["sample_times"]]
        )
        return True
    except (KeyError, TypeError, ValueError):
        return False


def has_ready_description(catalog, shot, root):
    """Check any model recipe for a ready observation with intact source-aligned evidence."""
    return any(
        record["status"] == "ready" and _reusable_evidence(shot, record, root)
        for record in catalog.descriptions_for(shot["shot_id"])
    )


def _recoverable_description(row):
    """Parse a saved batch locally without publishing or requesting a new response."""
    if row["status"] == "ready" or row["raw_response"] is None:
        return None
    try:
        parsed = parse_description_batch(row["raw_response"], row["response_ids"])
    except (ValueError, TypeError):
        return None
    match = next((d for d in parsed if d.scene_id == row["response_index"]), None)
    return match.model_dump(exclude={"scene_id"}) if match is not None else None


def describe_source(
    video_path,
    catalog_path,
    provider,
    *,
    limit=5,
    batch_size=5,
    max_frames=DESCRIPTION_FRAME_LIMIT,
    prepare_only=False,
    review_path=None,
    additional=None,
    job_path=None,
    reuse_ready=False,
    workers=1,
    selected_shot_ids=None,
    min_shot_seconds=0.0,
):
    """Prepare or describe a bounded sample; retain every completed response on disk.

    :param reuse_ready: Reuse intact ready observations across model recipes during automatic fill.
    :param workers: Concurrent independent provider calls; catalog writes remain on this thread.
    :param min_shot_seconds: Uniform sampling prefers shots at least this long when enough exist.
    """
    if (
        type(limit) is not int
        or not 1 <= limit <= 1000
        or type(batch_size) is not int
        or not 1 <= batch_size <= 15
    ):
        raise ValueError("Use limit 1–1000 and batch_size 1–15")
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Description workers must be an integer from 1 to 8")
    if type(min_shot_seconds) not in (int, float) or not math.isfinite(min_shot_seconds) or min_shot_seconds < 0:
        raise ValueError("Minimum shot length must be finite and nonnegative")
    source, database = Path(video_path).resolve(), Path(catalog_path).resolve()
    if source == database:
        raise ValueError("Catalog must differ from the source")
    if additional is not None:
        if type(additional) is not int or not 1 <= additional <= 1000 or limit != 5 or job_path is None:
            raise ValueError("Additional descriptions need quota 1–1000, a job path and no custom limit")
        job_path = Path(job_path).resolve()
        if job_path in (source, database) or job_path.suffix.lower() != ".json":
            raise ValueError("The job must be a separate JSON file")
        review_path = review_path or job_path.with_suffix(".review.html")
    elif job_path is not None:
        raise ValueError("A job path requires additional descriptions")
    review_path = _review_destination(source, database, review_path)
    recipe = source_description_recipe(provider, max_frames)
    with description_lock(database), SourceCatalog(database) as catalog:
        snapshot = _snapshot(catalog, source)
        shots = snapshot["shots"]
        job = None
        if selected_shot_ids is not None:
            if additional is not None:
                raise ValueError("Use either additional or selected_shot_ids, not both")
            if isinstance(selected_shot_ids, (str, bytes)) or not selected_shot_ids:
                raise ValueError("selected_shot_ids must be a non-empty sequence of shot IDs")
            by_id = {shot["shot_id"]: shot for shot in shots}
            selected = []
            seen = set()
            for sid in selected_shot_ids:
                if sid not in by_id:
                    raise ValueError(f"Unknown selected shot_id: {sid}")
                if sid not in seen:
                    seen.add(sid)
                    selected.append(by_id[sid])
            count = len(selected)
        elif additional is not None:
            job = prepare_additional_job(snapshot, catalog, recipe, job_path, additional)
            by_id = {shot["shot_id"]: shot for shot in shots}
            selected = [by_id[sid] for sid in job["selected_shot_ids"]]
            count = len(selected)
        else:
            # Very short shots cannot fill a cut at the minimum hold; prefer usable ones when enough exist.
            usable = [
                s
                for s in shots
                if s["candidate"]["source_end"] - s["candidate"]["source_start"] >= min_shot_seconds
            ]
            if len(usable) < min(limit, len(shots)):
                usable = shots
            count = min(limit, len(usable))
            indices = (
                [len(usable) // 2]
                if count == 1
                else [round(i * (len(usable) - 1) / (count - 1)) for i in range(count)]
            )
            selected = [usable[i] for i in indices]
        if reuse_ready:
            selected = [
                shot for shot in selected if not has_ready_description(catalog, shot, database.parent)
            ]
            count = len(selected)
        prepared = []
        for offset in range(0, count, batch_size):
            group = selected[offset : offset + batch_size]
            missing = []
            for shot in group:
                prior = next(
                    (
                        r
                        for r in catalog.descriptions_for(shot["shot_id"], recipe)
                        if _reusable_evidence(shot, r, database.parent)
                    ),
                    None,
                )
                if prior is not None:
                    prepared.append((shot, prior["evidence"]))
                else:
                    missing.append(shot)
            if missing:
                candidates = [
                    CandidateSegment.model_validate({**s["candidate"], "file_path": str(source)})
                    for s in missing
                ]
                cards, times = create_description_cards(candidates, max_frames=max_frames)
                prepare_description_batch(candidates, cards, times)
                cards = sorted(cards, key=lambda c: c.candidate_index)
                for shot, card, sample_times in zip(missing, cards, times):
                    image = save_evidence_image(database.parent, card.image_bytes)
                    prepared.append(
                        (
                            shot,
                            {
                                **image,
                                "sample_times": sample_times,
                                "source_range": [
                                    shot["candidate"]["source_start"],
                                    shot["candidate"]["source_end"],
                                ],
                                "mime_type": card.mime_type,
                            },
                        )
                    )
        if fingerprint_source(source) != snapshot["source_id"]:
            raise ValueError("Source changed while preparing evidence; no model request was made")
        order = {shot["shot_id"]: i for i, shot in enumerate(selected)}
        prepared.sort(key=lambda pair: order[pair[0]["shot_id"]])
        rows = [catalog.prepare_description(s["shot_id"], recipe, e) for s, e in prepared]
        ready_before_run = sum(r["status"] == "ready" for r in rows)
        recoverable = [_recoverable_description(row) for row in rows]
        locally_recoverable = sum(d is not None for d in recoverable)
        planned_batches = (len(rows) - ready_before_run - locally_recoverable + batch_size - 1) // batch_size
        model_dispatches = 0
        if not prepare_only:
            for row, description in zip(rows, recoverable):
                if description is not None:
                    catalog.finish_description(row["key"], description=description)
            pending = [
                (shot, catalog.get_description(row["key"]))
                for (shot, _), row in zip(prepared, rows)
                if catalog.get_description(row["key"])["status"] != "ready"
            ]
            capable = getattr(provider, "supports_concurrent_requests", False) is True
            worker_count = min(workers, max(1, planned_batches)) if capable else 1
            logger.info("Description scheduling: %d workers, %d batches", worker_count, planned_batches)
            with span("scene_descriptions.scheduling"):
                annotate_trace(
                    requested_workers=workers,
                    resolved_workers=worker_count,
                    concurrent_provider=capable,
                    batches=planned_batches,
                )
            pool_context = (
                ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="clipflow-catalog-describe")
                if worker_count > 1
                else nullcontext()
            )
            with pool_context as pool:
                for wave in range(0, len(pending), batch_size * worker_count):
                    requests = []
                    for offset in range(
                        wave, min(len(pending), wave + batch_size * worker_count), batch_size
                    ):
                        group = pending[offset : offset + batch_size]
                        candidates = [
                            CandidateSegment.model_validate({**s["candidate"], "file_path": str(source)})
                            for s, _ in group
                        ]
                        cards = [
                            SceneCard(
                                i,
                                read_evidence_image(database.parent, r["evidence"]),
                                r["evidence"]["mime_type"],
                            )
                            for i, (_, r) in enumerate(group)
                        ]
                        if any(c.image_bytes is None for c in cards):
                            raise ValueError("Evidence image disappeared before dispatch")
                        request = prepare_description_batch(
                            candidates, cards, [r["evidence"]["sample_times"] for _, r in group]
                        )
                        keys = [r["key"] for _, r in group]
                        logger.info(
                            "Describing %d scenes (%d/%d pending)",
                            len(group),
                            offset + len(group),
                            len(pending),
                        )
                        requests.append((keys, request, len(group)))
                    futures = (
                        [submit_with_trace(pool, provider.generate, request) for _, request, _ in requests]
                        if pool is not None
                        else [None] * len(requests)
                    )
                    first_error = None
                    for (keys, request, group_size), future in zip(requests, futures):
                        try:
                            model_dispatches += 1
                            raw = future.result() if future is not None else provider.generate(request)
                        except Exception as error:
                            for key in keys:
                                catalog.finish_description(key, error=str(error) or type(error).__name__)
                            if first_error is None:
                                first_error = error
                            continue
                        catalog.save_description_responses(keys, raw)
                        try:
                            parsed = parse_description_batch(raw, range(group_size))
                        except ValueError as error:
                            for key in keys:
                                catalog.finish_description(key, error=str(error))
                            if first_error is None:
                                first_error = error
                            continue
                        by_id = {description.scene_id: description for description in parsed}
                        for i, key in enumerate(keys):
                            catalog.finish_description(
                                key, description=by_id[i].model_dump(exclude={"scene_id"})
                            )
                    if first_error is not None:
                        raise first_error
        records = [catalog.get_description(row["key"]) for row in rows]
        review = export_description_review(
            snapshot,
            records,
            database.parent,
            review_path or database.parent / "reviews" / f"{snapshot['source_id'][:16]}.html",
        )
        job_report = (
            {
                "job": str(job_path),
                "new_scene_quota": additional,
                "already_ready": len(job["baseline_ready_ids"]),
                "ready_before_run": ready_before_run,
                "locally_recoverable": locally_recoverable,
                "planned_batches": planned_batches,
                "model_dispatches": model_dispatches,
                "catalog_ready": sum(
                    any(r["status"] == "ready" for r in catalog.descriptions_for(s["shot_id"], recipe))
                    for s in shots
                ),
            }
            if job is not None
            else {}
        )
        return {
            "source_id": snapshot["source_id"],
            "selected": count,
            **{
                status: sum(r["status"] == status for r in records)
                for status in ("pending", "ready", "failed")
            },
            "review": review,
            "prepare_only": prepare_only,
            **job_report,
        }


def review_source(video_path, catalog_path, *, review_path=None):
    """Export persisted observations for an indexed source without model calls."""
    source, database = Path(video_path).resolve(), Path(catalog_path).resolve()
    if source == database:
        raise ValueError("Catalog must differ from the source")
    review_path = _review_destination(source, database, review_path)
    with SourceCatalog(database) as catalog:
        snapshot = _snapshot(catalog, source)
        records = [row for shot in snapshot["shots"] for row in catalog.descriptions_for(shot["shot_id"])]
        return export_description_review(
            snapshot,
            records,
            database.parent,
            review_path or database.parent / "reviews" / f"{snapshot['source_id'][:16]}.html",
        )
