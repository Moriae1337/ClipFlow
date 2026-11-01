"""Reuse the existing music pacing planner with cached text-only requests."""

import json
from dataclasses import replace
from pathlib import Path

from clipflow.application.catalog.cache import cached_catalog_request
from clipflow.music import interpret_music
from clipflow.planning import plan_music_pacing


def cached_sequence_pacing(
    root, provider, music, interpretation_path, brief, *, max_shot_duration, scene_count
):
    """Load validated existing audio evidence and cache at most two pacing requests."""
    path = Path(interpretation_path)
    identity = json.loads(path.read_text(encoding="utf-8"))["identity"]
    if identity["requested_start"] > music.best_start or identity["requested_end"] < music.best_end:
        raise ValueError("Cached audio interpretation does not cover the comparison window")

    def forbidden(request):
        raise RuntimeError("This operation forbids new audio-model requests")

    interpretation = interpret_music(
        music.file_path,
        identity["requested_start"],
        identity["requested_end"],
        model=identity["model"],
        cache_dir=path.parent,
        dispatch=forbidden,
    )
    if interpretation.status != "observed" or not interpretation.provenance.cache_hit:
        raise ValueError("A valid cached audio interpretation for this track is required")
    stages = []

    class CachedProvider:
        def generate(self, request, repair_hint=None):
            if repair_hint:
                request = replace(
                    request, system_prompt=request.system_prompt + "\nRepair guidance: " + repair_hint
                )
            raw, metadata = cached_catalog_request(root, request, provider, "sequence-pacing")
            stages.append(metadata)
            return raw

    grid = plan_music_pacing(
        CachedProvider(),
        music,
        interpretation.model_dump(mode="json"),
        brief,
        max_shot_duration=max_shot_duration,
        scene_count=scene_count,
    )
    return grid, dict(
        requests=stages,
        model_dispatches=sum(s["model_dispatches"] for s in stages),
        interpretation=interpretation.model_dump(mode="json"),
    )
