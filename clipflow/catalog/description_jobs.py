"""Freeze bounded additional-description selections independently of batch size."""

import json

from clipflow.infrastructure.json_io import write_json_atomic


def prepare_additional_job(snapshot, catalog, recipe, path, quota):
    """Create or validate an immutable job against one source, analysis and recipe.

    :returns: Fixed shot IDs and the ready baseline; completed jobs never expand.
    """
    shots = {s["shot_id"]: s for s in snapshot["shots"]}
    scope = {
        "version": 1,
        "source_id": snapshot["source_id"],
        "analysis_id": snapshot["analysis_id"],
        "recipe": recipe,
        "quota": quota,
        "selection": "farthest-source-midpoint-v1",
    }
    if path.exists():
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(job, dict) or any(job.get(k) != v for k, v in scope.items()):
                raise ValueError("scope differs; use the original settings or a new job path")
            selected, baseline = job["selected_shot_ids"], job["baseline_ready_ids"]
            if (
                not isinstance(selected, list)
                or not isinstance(baseline, list)
                or any(not isinstance(s, str) for s in selected + baseline)
                or len(set(selected)) != len(selected)
                or len(set(baseline)) != len(baseline)
                or not set(selected + baseline) <= set(shots)
                or set(selected) & set(baseline)
                or len(selected) != min(quota, len(shots) - len(baseline))
            ):
                raise ValueError("invalid or unknown selected/baseline IDs")
            return job
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid description job: {error}") from error
    baseline = [
        sid for sid in shots if any(r["status"] == "ready" for r in catalog.descriptions_for(sid, recipe))
    ]
    midpoint = {
        sid: (s["candidate"]["source_start"] + s["candidate"]["source_end"]) / 2 for sid, s in shots.items()
    }
    remaining = set(shots) - set(baseline)
    anchors = [midpoint[sid] for sid in baseline]
    selected = []
    center = (min(midpoint.values()) + max(midpoint.values())) / 2 if midpoint else 0
    # ponytail: quadratic gap selection is bounded to this small import job; index gaps for large imports.
    while remaining and len(selected) < quota:
        sid = max(
            remaining,
            key=lambda s: (
                min(abs(midpoint[s] - a) for a in anchors) if anchors else -abs(midpoint[s] - center),
                -midpoint[s],
                s,
            ),
        )
        remaining.remove(sid)
        selected.append(sid)
        anchors.append(midpoint[sid])
    job = {
        **scope,
        "baseline_ready_ids": baseline,
        "selected_shot_ids": [sid for sid in shots if sid in set(selected)],
    }
    write_json_atomic(path, job, ensure_ascii=False, overwrite=False)
    return job
