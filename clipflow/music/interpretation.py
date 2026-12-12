"""Independent, cached character interpretation on the original music clock."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
import uuid
from pathlib import Path
from typing import Callable, Optional, Union

from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.music.constants import PREPROCESSING, PROMPT_VERSION
from clipflow.music.models import (
    AudioInterpretationRequest,
    AudioInterpretationResponse,
    MusicDescription,
    MusicInterpretation,
    MusicInterpretationProvenance,
)
from clipflow.music.prompts import SYSTEM_PROMPT


def _validate_window(start: float, end: float) -> None:
    """Validate source-music seconds before any preparation or dispatch."""
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("Music window must have finite increasing nonnegative bounds")


def unknown_music_interpretation(
    start: float, end: float, *, description: Optional[str] = None
) -> MusicInterpretation:
    """Prepare explicit unknown or user-described evidence without accessing audio."""
    _validate_window(start, end)
    return MusicInterpretation(
        status="user_description" if description else "unknown",
        character=description or "unknown",
        uncertainty=["No automatic audio interpretation"],
        provenance=MusicInterpretationProvenance(
            source="user_brief" if description else "unknown",
            requested_start=start,
            requested_end=end,
            excerpt_start=start,
            excerpt_end=end,
        ),
    )


def _manifest(audio_path, start, end, model, provider) -> dict:
    """Rebuild the recording identity from the source and the requested music window."""
    _validate_window(start, end)
    if not model or not model.strip():
        raise ValueError("An explicit audio model is required")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("Music provider must be a nonempty identifier")
    path = Path(audio_path)
    fingerprint = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            fingerprint.update(chunk)
    duration = float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    # Resampled sample counts and container durations can differ by a fraction of a millisecond.
    if not math.isfinite(duration) or end > duration + 1e-3 or start >= duration:
        raise ValueError("Requested music window exceeds readable audio duration")
    excerpt_start, excerpt_end = max(0.0, start - 5), min(duration, end + 5)
    return {
        "format": "music-audio-recording-v1",
        "provider": provider,
        "model": model,
        "content_sha256": fingerprint.hexdigest(),
        "requested_start": start,
        "requested_end": end,
        "excerpt_start": excerpt_start,
        "excerpt_end": excerpt_end,
        "preprocessing": PREPROCESSING,
        "prompt_version": PROMPT_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "schema": MusicDescription.model_json_schema(),
    }


def _verified_observation(saved: dict, manifest: dict) -> Optional[MusicInterpretation]:
    """Return only a matching observation with no new latency or model usage."""
    try:
        result = MusicInterpretation.model_validate(saved["interpretation"])
        if (saved["identity"] != manifest or result.status != "observed"
                or result.provenance.identity != digest_json(manifest)
                or result.provenance.provider != manifest["provider"]
                or result.provenance.model != manifest["model"]
                or saved["response_sha256"] != digest_json(result.model_dump(mode="json"))):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    result.provenance.cache_hit = True
    result.provenance.usage = {}
    result.provenance.latency_seconds = 0
    return result


def load_music_observation(audio_path: Union[str, Path], saved: dict) -> Optional[MusicInterpretation]:
    """Validate the given recording without encoding audio or dispatching a request."""
    try:
        identity = saved["identity"]
        manifest = _manifest(audio_path, identity["requested_start"], identity["requested_end"],
                             identity["model"], identity["provider"])
    except (KeyError, TypeError, AttributeError):
        return None
    return _verified_observation(saved, manifest)


def interpret_music(
    audio_path: Union[str, Path],
    start: float,
    end: float,
    *,
    model: str,
    provider: str = "unspecified",
    cache_dir: Optional[Union[str, Path]] = None,
    recording_dir: Optional[Union[str, Path]] = None,
    dispatch: Callable[[AudioInterpretationRequest], AudioInterpretationResponse],
) -> MusicInterpretation:
    """Interpret one source excerpt with up to five seconds of context per side.

    No request runs on a valid cache hit; provider failures remain explicit unknowns.
    The caller owns authorization, budget reservation and any deliberate retry.

    :param provider: Identity of the supplied dispatcher for cache separation and provenance.
    """
    manifest = _manifest(audio_path, start, end, model, provider)
    path = Path(audio_path)
    excerpt_start, excerpt_end = manifest["excerpt_start"], manifest["excerpt_end"]
    key = digest_json(manifest)
    cache_path = Path(cache_dir) / (key + ".json") if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
        except ValueError:
            saved = {}
        cached = _verified_observation(saved, manifest)
        if cached is not None:
            return cached
    provenance = MusicInterpretationProvenance(
        provider=manifest["provider"],
        model=model,
        content_sha256=manifest["content_sha256"],
        identity=key,
        requested_start=start,
        requested_end=end,
        excerpt_start=excerpt_start,
        excerpt_end=excerpt_end,
        preprocessing=PREPROCESSING,
        prompt_version=PROMPT_VERSION,
    )
    started = time.perf_counter()
    raw = None
    try:
        audio = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-ss",
                repr(excerpt_start),
                "-t",
                repr(excerpt_end - excerpt_start),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
        ).stdout
        if len(audio) < 80:
            raise ValueError("Prepared audio is empty")
        provenance.audio_sha256 = hashlib.sha256(audio).hexdigest()
        request = AudioInterpretationRequest(
            model,
            audio,
            excerpt_start,
            excerpt_end,
            system_prompt=SYSTEM_PROMPT,
            response_schema=MusicDescription,
        )
        response = dispatch(request)
        raw = response.payload
        provenance.usage = response.usage
        parsed = (
            MusicDescription.model_validate_json(raw)
            if isinstance(raw, str)
            else MusicDescription.model_validate(raw)
        )
        # Providers may round source-clock timestamps to milliseconds.
        if any(
            item.start < excerpt_start - 1e-3 or item.end > excerpt_end + 1e-3
            for item in [*parsed.passages, *parsed.lyrics]
        ):
            raise ValueError("Interpretation timestamps exceed original-source excerpt bounds")
        for item in [*parsed.passages, *parsed.lyrics]:
            item.start = max(item.start, excerpt_start)
            item.end = min(item.end, excerpt_end)
            if item.end <= item.start:
                raise ValueError("Interpretation interval is empty inside the excerpt")
        provenance.source = "audio_model"
        result = MusicInterpretation(**parsed.model_dump(), status="observed", provenance=provenance)
    except Exception as error:
        provenance.failure = type(error).__name__
        result = MusicInterpretation(
            character="unknown",
            status="unknown",
            uncertainty=["Automatic audio interpretation failed"],
            provenance=provenance,
        )
    provenance.latency_seconds = time.perf_counter() - started
    if recording_dir is not None:
        write_json_atomic(
            Path(recording_dir) / f"audio-{key}-{uuid.uuid4().hex}.json",
            {
                "request": {**manifest, "audio_sha256": provenance.audio_sha256},
                "response": raw,
                "usage": provenance.usage,
                "latency_seconds": provenance.latency_seconds,
                "failure": provenance.failure,
            },
        )
    if cache_path is not None and result.status == "observed":
        value = result.model_dump(mode="json")
        write_json_atomic(
            cache_path, {"identity": manifest, "interpretation": value, "response_sha256": digest_json(value)}
        )
    return result
