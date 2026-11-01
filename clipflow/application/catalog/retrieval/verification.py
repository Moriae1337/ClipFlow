"""Compose visual search checks with verified assets and a durable response cache."""

from pathlib import Path

from clipflow.application.catalog.cache import cached_catalog_request
from clipflow.catalog.cache import read_evidence_image
from clipflow.contracts.media import SceneCard
from clipflow.scenes import parse_search_verification, prepare_search_verification


def verify_search_pool(root, groups, pool, provider):
    """Verify only budgeted query-shot pairs; cache raw output before validation.

    :raises ValueError: Missing/corrupt evidence or incomplete model decisions.
    """
    root = Path(root)
    shots = list(pool)
    indices = {sid: i for i, sid in enumerate(shots)}
    pairs = [
        (q, indices[h["shot_id"]]) for q, g in enumerate(groups) for h in g["hits"] if h["shot_id"] in indices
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
    request = prepare_search_verification([g["query"] for g in groups], scenes, cards, pairs)
    raw, metadata = cached_catalog_request(root, request, provider, "search-verifications")
    decisions = parse_search_verification(raw, pairs)
    return dict(
        decisions=[
            dict(query_index=d.query_index, shot_id=shots[d.scene_id], verdict=d.verdict, reason=d.reason)
            for d in decisions
        ],
        **metadata,
    )
