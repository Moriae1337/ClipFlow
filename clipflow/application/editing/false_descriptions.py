"""Find shot descriptions that image checks keep contradicting, and send them back to be described."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Live e9bf737e (diavolo): 7 shots rejected for 2+ needs scored < 0.3 between description and reasons;
# no shot of three good runs (1f7d7f7d, 33c6c1bb, 8578d5b4) did.
FALSE_DESCRIPTION_SIMILARITY = 0.3


def _text(description: dict) -> str:
    return " ".join(description.get(k, "") for k in ("subject", "action", "final_visible_state"))


def false_descriptions(reports: list, encoder) -> list:
    """Description keys whose shot was rejected for two needs with reasons unlike its description.

    A shot confirmed for any need keeps its description.
    :param reports: Verified retrieval reports, each with ``parts`` and ``retrieval_pool``.
    :param encoder: Text encoder returning normalized vectors.
    """
    pool, reasons, confirmed = {}, {}, set()
    for report in reports:
        pool.update({hit["shot_id"]: hit for hit in report.get("retrieval_pool", [])})
        for part in report.get("parts", []):
            for c in part["candidates"]:
                if c.get("verdict") == "confirmed":
                    confirmed.add(c["shot_id"])
                elif c.get("verdict") == "rejected" and c.get("reason"):
                    reasons.setdefault(c["shot_id"], {})[part["visual_query"]] = c["reason"]
    suspects = [s for s, r in reasons.items() if len(r) >= 2 and s not in confirmed and s in pool]
    if not suspects:
        return []
    pairs = [(s, _text(pool[s]["description"]), reason) for s in suspects for reason in reasons[s].values()]
    left, right = encoder.encode([p[1] for p in pairs]), encoder.encode([p[2] for p in pairs])
    best: dict = {}
    for (sid, _, _), a, b in zip(pairs, left, right):
        best[sid] = max(best.get(sid, -1.0), float(sum(x * y for x, y in zip(a, b))))
    return [pool[s]["description_key"] for s in suspects if best[s] < FALSE_DESCRIPTION_SIMILARITY]


def retire_false_descriptions(job_dir, catalog_path, encoder=None) -> list:
    """Retire false descriptions found in a job's verified reports; never fails the edit.

    :returns: The retired description keys.
    """
    try:
        from clipflow.catalog import SourceCatalog
        from clipflow.catalog.cache import description_lock

        reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(job_dir).rglob("verified-*.json"))]
        if not any(r.get("parts") for r in reports):
            return []
        if encoder is None:
            from clipflow.catalog.encoder import LocalTextEncoder

            encoder = LocalTextEncoder()
        keys = false_descriptions(reports, encoder)
        if keys:
            with description_lock(catalog_path), SourceCatalog(catalog_path) as catalog:
                for key in keys:
                    catalog.retire_description(key)
            logger.info("Retired %d false shot descriptions for re-description", len(keys))
        return keys
    except Exception:  # A cleanup for the next run must never fail this one.
        logger.exception("Could not retire false shot descriptions")
        return []
