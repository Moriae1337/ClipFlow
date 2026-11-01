"""Prepare catalog evidence and stable identities independently of SQL storage."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Container, Iterable
from pathlib import Path
from typing import Any, Optional

from clipflow.contracts.media import CandidateSegment


def encode_json(value: Any) -> str:
    """Serialize canonical catalog JSON without accepting nonfinite values."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def payload_identity(value: Any) -> str:
    """Hash the exact canonical JSON bytes used by durable catalog identities."""
    return hashlib.sha256(encode_json(value).encode("utf-8")).hexdigest()


def _finite(value: Any) -> bool:
    """Accept finite built-in numbers while excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


def prepare_motion_profiles(
    profiles: Optional[Iterable[dict[str, Any]]], bounds: Container[tuple[float, float]]
) -> dict[tuple[float, float], dict[str, Any]]:
    """Validate measured source-time samples without filling missing evidence."""
    result = {}
    for profile in profiles or []:
        key = (profile["source_start"], profile["source_end"])
        if key not in bounds or key in result:
            raise ValueError("Motion profiles must match distinct supplied candidates")
        if profile.get("complete") is not True:
            raise ValueError("Incomplete motion analysis cannot be published")
        if (
            not isinstance(profile.get("method"), str)
            or not profile["method"].strip()
            or not _finite(profile.get("fps"))
            or profile["fps"] <= 0
        ):
            raise ValueError("Motion profiles need method and source frame rate")
        previous = None
        for sample in profile["samples"]:
            time, score = sample["time"], sample["score"]
            if (
                not _finite(time)
                or not _finite(score)
                or not key[0] <= time < key[1]
                or not 0 <= score <= 1
                or previous is not None
                and time <= previous
            ):
                raise ValueError("Motion samples must be finite, ordered and within source bounds")
            previous = time
        encode_json(profile)
        result[key] = profile
    return result


def prepare_candidates(
    path: Path, candidates: Iterable[CandidateSegment], analysis_version: str
) -> dict[tuple[float, float], dict[str, Any]]:
    """Validate source intervals and JSON before hashing or opening a write transaction.

    :param path: Resolved source path used to reject candidates from other files.
    """
    if not isinstance(analysis_version, str) or not analysis_version.strip() or not candidates:
        raise ValueError("Source analysis needs a version and nonempty candidates")
    prepared = {}
    for candidate in candidates:
        key = (float(candidate.source_start), float(candidate.source_end))
        if (
            Path(candidate.file_path).resolve() != path
            or key in prepared
            or not all(_finite(value) for value in key)
            or not 0 <= key[0] < key[1]
        ):
            raise ValueError("Candidates must identify distinct finite intervals in this source")
        if candidate.peak_motion_time is not None and (
            not _finite(candidate.peak_motion_time) or not key[0] <= candidate.peak_motion_time < key[1]
        ):
            raise ValueError("Motion peak must lie within the source candidate")
        prepared[key] = candidate.model_dump(exclude={"asset_id", "file_path"})
        encode_json(prepared[key])
    return prepared


def validate_description_result(description: Any, error: Any) -> None:
    """Require exactly one nonempty description or explicit failure before publication."""
    if (description is None) == (error is None):
        raise ValueError("Provide either a description or an error")
    if description is not None and (not isinstance(description, dict) or not description):
        raise ValueError("Description must be a nonempty validated object")
