"""Independent, cached character interpretation on the original music clock."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Union

from clipflow.infrastructure.json_io import write_json_atomic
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


def _digest(value: Any) -> str:
    """Hash a stable JSON identity."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _sdk_schema(value: Any) -> Any:
    """Translate local validation constraints to the Gemini response-schema subset."""
    if isinstance(value, list):
        return [_sdk_schema(item) for item in value]
    if isinstance(value, dict):
        # The original Pydantic schema still enforces strict bounds after parsing.
        return {
            ("minimum" if key == "exclusiveMinimum" else key): _sdk_schema(item)
            for key, item in value.items()
            if key != "additionalProperties"
        }
    return value


def analyze_audio_request(
    request: AudioInterpretationRequest, *, api_key: Optional[str] = None
) -> AudioInterpretationResponse:
    """Dispatch one inline audio request with structured output and no SDK retries."""
    if not request.model.startswith("gemini-"):
        raise ValueError("This adapter requires an explicitly selected Gemini audio model")
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("Gemini audio interpretation requires an API key")
    from google import genai
    from google.genai import types

    if not all(
        hasattr(types, name)
        for name in (
            "HttpRetryOptions",
            "Part",
            "GenerateContentConfig",
        )
    ):
        raise RuntimeError("Installed SDK lacks required audio/structured-output capability")
    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(
            timeout=120000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    try:
        contents: list[types.PartUnionDict] = [
            json.dumps(
                {
                    "excerpt_start": request.excerpt_start,
                    "excerpt_end": request.excerpt_end,
                    "timestamp_axis": "original source music seconds",
                }
            ),
            types.Part.from_bytes(data=request.audio_bytes, mime_type="audio/wav"),
        ]
        response = client.models.generate_content(
            model=request.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=request.system_prompt,
                response_mime_type="application/json",
                response_schema=_sdk_schema(request.response_schema.model_json_schema()),
            ),
        )
        usage = getattr(response, "usage_metadata", None)
        counts = {}
        for name, attribute in (
            ("input_tokens", "prompt_token_count"),
            ("output_tokens", "candidates_token_count"),
            ("thinking_tokens", "thoughts_token_count"),
            ("total_tokens", "total_token_count"),
        ):
            value = getattr(usage, attribute, None)
            if value is not None:
                counts[name] = int(value)
        for detail in getattr(usage, "prompt_tokens_details", None) or []:
            modality = str(getattr(detail, "modality", "")).upper()
            if modality.endswith("AUDIO"):
                counts["audio_tokens"] = counts.get("audio_tokens", 0) + int(detail.token_count)
        return AudioInterpretationResponse(response.text or "", usage=counts)
    finally:
        client.close()


def interpret_music(
    audio_path: Union[str, Path],
    start: float,
    end: float,
    *,
    model: str,
    api_key: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    recording_dir: Optional[Union[str, Path]] = None,
    dispatch: Optional[Callable[[AudioInterpretationRequest], AudioInterpretationResponse]] = None,
) -> MusicInterpretation:
    """Interpret one source excerpt with up to five seconds of context per side.

    No request runs on a valid cache hit; provider failures remain explicit unknowns.
    The caller owns authorization, budget reservation and any deliberate retry.
    """
    _validate_window(start, end)
    if not model or not model.strip():
        raise ValueError("An explicit audio model is required")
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
    manifest = {
        "format": "music-audio-recording-v1",
        "provider": "gemini",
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
    key = _digest(manifest)
    cache_path = Path(cache_dir) / (key + ".json") if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        try:
            saved = json.loads(cache_path.read_text(encoding="utf-8"))
            result = MusicInterpretation.model_validate(saved["interpretation"])
            if (
                saved["identity"] == manifest
                and result.provenance.identity == key
                and result.status == "observed"
                and saved["response_sha256"] == _digest(result.model_dump(mode="json"))
            ):
                result.provenance.cache_hit = True
                result.provenance.usage = {}
                result.provenance.latency_seconds = 0
                return result
        except (ValueError, KeyError, TypeError):
            pass
    provenance = MusicInterpretationProvenance(
        provider="gemini",
        model=model,
        content_sha256=fingerprint.hexdigest(),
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
        if dispatch is None:
            response = analyze_audio_request(request, api_key=api_key)
        else:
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
            cache_path, {"identity": manifest, "interpretation": value, "response_sha256": _digest(value)}
        )
    return result
