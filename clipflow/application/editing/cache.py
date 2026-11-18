"""Persist exact structured-model requests before downstream validation."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from clipflow.catalog.cache import description_lock
from clipflow.infrastructure.json_io import digest_json, write_json_atomic


def cached_catalog_request(root, request, provider, namespace):
    """Save a raw structured response before validation, reusing its exact inputs."""
    if namespace not in (
        "search-verifications",
        "sequence-needs",
        "sequence-selections",
        "sequence-pacing",
        "sequence-outlines",
        "chapter-assembly",
        "library-fusion",
        "library-cut-audit",
        "dialogue-moments",
        "dialogue-retrieved-moments",
        "dialogue-query-plan",
        "dialogue-sequences",
        "dialogue-delivery",
        "dialogue-music-fit",
        "dialogue-visual-outline",
        "dialogue-trim-audit",
        "block-summaries",
        "block-selections",
        "map-outlines",
        "episode-maps",
    ):
        raise ValueError("Unknown catalog request cache")
    identity = deepcopy(
        dict(
            version=1,
            provider=provider.name,
            model=provider.model,
            prompt=request.system_prompt,
            schema=request.response_schema.model_json_schema(),
            storyboard=request.storyboard,
            images=[hashlib.sha256(c.image_bytes).hexdigest() for c in request.scene_cards],
        )
    )
    key = digest_json(identity, ensure_ascii=False)
    path = Path(root) / namespace / f"{key}.json"
    with description_lock(path):
        cached = path.exists()
        if cached:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["identity"] != identity:
                raise ValueError("Verification cache identity mismatch")
            raw = saved["response"]
        else:
            raw = provider.generate(request)
            if (
                request.system_prompt != identity["prompt"]
                or request.storyboard != identity["storyboard"]
                or request.response_schema.model_json_schema() != identity["schema"]
                or [hashlib.sha256(c.image_bytes).hexdigest() for c in request.scene_cards]
                != identity["images"]
            ):
                raise ValueError("Provider mutated request evidence")
            write_json_atomic(
                path, dict(identity=identity, response=raw), ensure_ascii=False, overwrite=False
            )
    return raw, dict(
        model_dispatches=int(not cached),
        cache_hit=cached,
        cache_key=key,
        provider=provider.name,
        model=provider.model,
        namespace=namespace,
    )
