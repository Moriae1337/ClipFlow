"""Explicit Gemini audio capability, independent of image planning adapters."""

import json
import os
from typing import Any, Optional

from clipflow.music.models import AudioInterpretationRequest, AudioInterpretationResponse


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
