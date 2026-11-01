"""Prepare reusable catalog observations and bounded retrieval evidence."""

from typing import Any

from clipflow.catalog.cache import read_evidence_image
from clipflow.catalog.retrieval.semantic import hybrid_search
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.scenes import SceneDescription, prepare_description_batch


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


def prepare_retrieval_batch(catalog, snapshot, needs, encoder, root, minimum_shot_duration=0):
    """Prepare six hits per need and at most twenty validated source evidence assets."""
    groups = [
        dict(
            query=p.visual_query,
            hits=hybrid_search(
                catalog.connection,
                snapshot["analysis_id"],
                p.visual_query,
                encoder,
                limit=6,
                min_similarity=0.30,
                min_duration=minimum_shot_duration,
            ),
        )
        for p in needs.parts
    ]
    pool: dict[str, dict[str, Any]] = {}
    for rank in range(6):
        for group in groups:
            if rank < len(group["hits"]) and len(pool) < 20:
                hit = group["hits"][rank]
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
