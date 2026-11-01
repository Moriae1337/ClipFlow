"""Scene cache payloads and extraction owned by the scene feature."""

from __future__ import annotations

import io
import json
import math
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from clipflow.contracts.media import CandidateSegment


def read_candidates(entry: Path, source_path: Path, asset_id: str) -> Optional[list[CandidateSegment]]:
    """Read candidate payloads and remap caller identity; invalid entries are misses.

    :param entry: Path to cached JSON file.
    :param source_path: Path to original video file.
    :param asset_id: Target asset identifier.
    :returns: List of CandidateSegment instances, or None on read failure.
    """
    try:
        payload = json.loads(entry.read_text(encoding="utf-8"))
        return [
            CandidateSegment.model_validate({**item, "asset_id": asset_id, "file_path": str(source_path)})
            for item in payload["candidates"]
        ]
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None


def candidates_for(
    store: Any,
    entry: Path,
    source_path: Path,
    asset_id: str,
    target_segment_dur: Optional[float],
    extract: Callable,
    annotate_trace: Callable,
    logger: Any,
) -> list[CandidateSegment]:
    """Reuse valid candidates or extract once, preserving order and source clocks.

    :param store: Storage cache backend instance.
    :param entry: Cache file path.
    :param source_path: Video file path.
    :param asset_id: Target asset identifier.
    :param target_segment_dur: Optional maximum segment duration.
    :param extract: Extraction callable when cache misses.
    :param annotate_trace: Trace annotation callback.
    :param logger: Logger instance.
    :returns: List of CandidateSegment instances.
    """
    candidates = store._read_candidates(entry, source_path, asset_id)
    annotate_trace(source=source_path.name, cache_hit=candidates is not None)
    if candidates is not None:
        store._touch(entry)
        annotate_trace(candidate_count=len(candidates))
        logger.info("Video analysis cache hit: %s (%d scenes)", source_path.name, len(candidates))
        return candidates

    candidates = extract(str(source_path), asset_id=asset_id, target_segment_dur=target_segment_dur)
    payload = {
        "candidates": [candidate.model_dump(exclude={"asset_id", "file_path"}) for candidate in candidates]
    }
    try:
        store._write_atomic(entry, json.dumps(payload).encode("utf-8"))
    except OSError as error:
        logger.warning("Could not save video analysis cache: %s", error)
    logger.info("Video analysis cache miss: %s (%d scenes)", source_path.name, len(candidates))
    annotate_trace(candidate_count=len(candidates))
    return candidates


def card_images_for(
    store: Any,
    entry: Path,
    source_path: Path,
    candidates: list[CandidateSegment],
    create: Callable,
    width: int,
    height: int,
    jpeg_quality: int,
    annotate_trace: Callable,
    logger: Any,
) -> list[bytes]:
    """Reuse or encode stored JPEGs in requested source-group sampling order.

    :param store: Storage cache backend instance.
    :param entry: Cache zip archive file path.
    :param source_path: Video file path.
    :param candidates: Candidate segments.
    :param create: Function creating SceneCard objects on cache miss.
    :param width: Contact sheet width.
    :param height: Contact sheet height.
    :param jpeg_quality: Compression quality.
    :param annotate_trace: Trace annotation callback.
    :param logger: Logger instance.
    :returns: List of raw JPEG bytes in candidate order.
    """
    try:
        with zipfile.ZipFile(entry) as archive:
            images = [archive.read(f"{index:06d}.jpg") for index in range(len(candidates))]
        store._touch(entry)
        annotate_trace(cache_hit=True)
        logger.info("Scene-card cache hit: %s (%d cards)", source_path.name, len(images))
        return images
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        pass
    annotate_trace(cache_hit=False)

    cards = create(
        candidates,
        width=width,
        height=height,
        jpeg_quality=jpeg_quality,
    )
    images = [card.image_bytes for card in cards]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for index, image in enumerate(images):
            archive.writestr(f"{index:06d}.jpg", image)
    try:
        store._write_atomic(entry, buffer.getvalue())
    except OSError as error:
        logger.warning("Could not save scene-card cache: %s", error)
    logger.info("Scene-card cache miss: %s (%d cards)", source_path.name, len(images))
    return images


def read_description(store: Any, key: str) -> Optional[dict]:
    """Read a description object and touch valid entries; corruption is a miss.

    :param store: Storage cache backend instance.
    :param key: Hexadecimal cache key.
    :returns: Dictionary description payload or None.
    """
    entry = store._path("descriptions", key, "json")
    try:
        payload = json.loads(entry.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        store._touch(entry)
        return payload
    except (OSError, ValueError):
        return None


def write_description(store: Any, key: str, payload: dict, logger: Any) -> None:
    """Publish description JSON with the existing encoding and I/O fallback.

    :param store: Storage cache backend instance.
    :param key: Hexadecimal cache key.
    :param payload: Dictionary to write as JSON.
    :param logger: Logger instance.
    """
    try:
        store._write_atomic(
            store._path("descriptions", key, "json"),
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
    except OSError as error:
        logger.warning("Could not save description cache: %s", error)


def _read_focus_payload(payload: Any, count: int) -> Optional[list[tuple[float, bool]]]:
    """Validate complete, finite focus pairs without coercing malformed values."""
    if not isinstance(payload, dict) or type(payload.get("format")) is not int or payload["format"] != 1:
        return None
    features = payload.get("features")
    if not isinstance(features, list) or len(features) != count:
        return None
    for feature in features:
        if (
            not isinstance(feature, (list, tuple))
            or len(feature) != 2
            or type(feature[0]) not in (int, float)
            or not 0 <= feature[0] <= 1
            or not math.isfinite(feature[0])
            or type(feature[1]) is not bool
        ):
            return None
    return [(float(score), abstract) for score, abstract in features]


def focus_features_for(
    store: Any,
    entry: Path,
    candidates: list[CandidateSegment],
    compute: Callable,
    annotate_trace: Callable,
    logger: Any,
) -> list[tuple[float, bool]]:
    """Reuse complete source-frame scores; transient decode fallbacks are never retained.

    :param store: Storage cache backend instance.
    :param entry: Path to cache file.
    :param candidates: Candidate segments.
    :param compute: Feature extraction callable on cache miss.
    :param annotate_trace: Trace annotation callback.
    :param logger: Logger instance.
    :returns: List of (saliency_score, is_abstract) tuples in candidate order.
    """
    try:
        features = _read_focus_payload(json.loads(entry.read_text(encoding="utf-8")), len(candidates))
    except (OSError, ValueError, TypeError):
        features = None
    annotate_trace(cache_hit=features is not None, candidate_count=len(candidates))
    if features is not None:
        store._touch(entry)
        logger.info("Visual focus cache hit: %s (%d scenes)", candidates[0].file_path, len(candidates))
        return features

    statuses: list[bool] = []
    features = compute(candidates, decode_status=statuses)
    payload = {"format": 1, "features": features}
    cacheable = (
        len(statuses) == len(candidates)
        and all(statuses)
        and _read_focus_payload(payload, len(candidates)) is not None
    )
    annotate_trace(cacheable=cacheable)
    if cacheable:
        try:
            store._write_atomic(entry, json.dumps(payload, allow_nan=False).encode("utf-8"))
        except OSError as error:
            logger.warning("Could not save visual focus cache: %s", error)
    logger.info(
        "Visual focus cache miss: %s (%d scenes; cacheable=%s)",
        candidates[0].file_path,
        len(candidates),
        cacheable,
    )
    return features
