"""Prepare hierarchical visual outlines with multiple needs per editorial chapter."""

import math
from pathlib import Path
from typing import Any

from clipflow.application.catalog.cache import cached_catalog_request
from clipflow.application.catalog.models import SequenceOutline
from clipflow.application.catalog.prompts import OUTLINE_PROMPT
from clipflow.application.catalog.validation import validate_sequence_outline
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock
from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import CandidateSegment
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.scenes import SceneDescription


def outline_source(
    video_path,
    catalog_path,
    *,
    theme,
    output_path,
    duration=40,
    chapter_count=4,
    provider=None,
    prepare_only=False,
):
    """Prepare a provider-free request or publish a cached text-only chapter outline.

    :raises ValueError: Invalid scope, missing indexed source or an existing output.
    """
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or type(chapter_count) is not int
        or not 1 <= chapter_count <= 8
        or not isinstance(theme, str)
        or not theme.strip()
    ):
        raise ValueError("Use positive finite duration, 1–8 chapters and a nonempty theme")
    if not prepare_only and provider is None:
        raise ValueError("Outline generation requires an explicitly configured provider")
    source, database, output = (Path(p).resolve() for p in (video_path, catalog_path, output_path))
    if (
        source == database
        or output.suffix.lower() != ".json"
        or output in (source, database)
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new JSON output separate from source and catalog")
    with description_lock(database), SourceCatalog(database) as catalog:
        source_id = fingerprint_source(source)
        snapshot = catalog.get_analysis(source_id, SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError("Run index-source before preparing an outline")
        scenes: list[dict[str, Any]] = []
        total_raw: float = 0
        for shot in snapshot["shots"]:
            candidate = CandidateSegment.model_validate(shot["candidate"])
            total_raw += candidate.duration
            record = next(
                (r for r in catalog.descriptions_for(shot["shot_id"]) if r["status"] == "ready"), None
            )
            if record is not None:
                description = SceneDescription.model_validate(
                    dict(scene_id=len(scenes), **record["description"])
                )
                scenes.append(
                    dict(
                        shot_id=shot["shot_id"],
                        description_key=record["key"],
                        available_duration=candidate.duration,
                        source_start=candidate.source_start,
                        source_end=candidate.source_end,
                        description=description.model_dump(exclude={"scene_id"}),
                    )
                )
        if len(scenes) > 100:
            raise ValueError(
                "Outline preview supports at most 100 described scenes; summarize larger catalogs first"
            )
        ready_raw = sum(s["available_duration"] for s in scenes)
        capacity = dict(
            total_shots=len(snapshot["shots"]),
            ready_shots=len(scenes),
            undescribed_shots=len(snapshot["shots"]) - len(scenes),
            total_raw_seconds=total_raw,
            ready_raw_seconds=ready_raw,
            raw_capacity_below_target=ready_raw < duration,
            limitation="Raw shot-duration sums are upper bounds, not verified distinct relevant safe capacity.",
        )
        data = dict(
            stage="sequence_outline",
            source_id=source_id,
            analysis_id=snapshot["analysis_id"],
            theme=theme.strip(),
            target_duration=duration,
            requested_chapters=chapter_count,
            capacity=capacity,
            scenes=scenes,
        )
        request = ModelRequest(OUTLINE_PROMPT, data, [], SequenceOutline)
        metadata = dict(model_dispatches=0)
        if prepare_only:
            report = dict(
                format=1,
                status="prepared",
                request=data,
                system_prompt=request.system_prompt,
                response_schema=SequenceOutline.model_json_schema(),
                capacity=capacity,
                **metadata,
            )
        else:
            if ready_raw < duration:
                raw = SequenceOutline(
                    status="insufficient_context",
                    summary="Described raw capacity is below target duration.",
                    chapters=[],
                ).model_dump_json()
            else:
                raw, metadata = cached_catalog_request(
                    database.parent, request, provider, "sequence-outlines"
                )
            outline, parts = validate_sequence_outline(
                raw, {s["shot_id"] for s in scenes}, duration, chapter_count
            )
            report = dict(
                format=1,
                source_id=source_id,
                analysis_id=snapshot["analysis_id"],
                theme=theme.strip(),
                target_duration=duration,
                capacity=capacity,
                parts=parts,
                **outline.model_dump(),
                **metadata,
            )
        if fingerprint_source(source) != source_id:
            raise ValueError("Source changed while preparing the outline")
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return dict(
            status=report["status"],
            output=str(output),
            model_dispatches=report["model_dispatches"],
            ready_shots=len(scenes),
            raw_seconds=ready_raw,
        )
