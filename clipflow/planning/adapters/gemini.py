"""Google Gemini adapter for the provider-neutral director contract."""

import json
from typing import Any, Optional

from clipflow.contracts.inference import DirectorRequest
from clipflow.planning.adapters.base import DirectorProvider
from clipflow.planning.adapters.constants import RETRYABLE_STATUS_CODES
from clipflow.tracing import annotate_trace


def _usage_tokens(response: Any) -> dict[str, int]:
    """Translate available provider token counts into shared trace fields."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {}
    fields = {
        "input_tokens": "prompt_token_count",
        "output_tokens": "candidates_token_count",
        "thinking_tokens": "thoughts_token_count",
        "total_tokens": "total_token_count",
    }
    return {
        name: int(value)
        for name, field in fields.items()
        if (value := getattr(usage, field, None)) is not None
    }


def _build_contents(request: DirectorRequest, repair_hint: Optional[str], types: Any) -> list[Any]:
    """Build ordered SDK content parts using the already loaded types module."""
    contents: list[Any] = [
        ((repair_hint + "\n") if repair_hint else "")
        + "Storyboard metadata:\n```json\n"
        + json.dumps(request.storyboard, ensure_ascii=False)
        + "\n```\nThe following labelled image parts are the scene cards."
    ]
    for card in sorted(request.scene_cards, key=lambda item: item.candidate_index):
        contents.extend(
            [
                f"SCENE_CARD scene_id={card.candidate_index}",
                types.Part.from_bytes(data=card.image_bytes, mime_type=card.mime_type),
            ]
        )
    return contents


class GeminiDirectorProvider(DirectorProvider):
    """Select scenes with Gemini image inputs and structured JSON output."""

    name = "gemini"
    supports_concurrent_requests = True
    default_model = "gemini-3.6-flash"
    api_key_env = "GEMINI_API_KEY"

    def _generate_once(self, request: DirectorRequest, repair_hint: Optional[str]) -> str:
        """Make one structured request with scene cards ordered by candidate index."""
        from google import genai
        from google.genai import types

        if not self.api_key:
            raise ValueError("Gemini API key is required. Pass api_key or set GEMINI_API_KEY.")
        contents = _build_contents(request, repair_hint, types)
        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(
                timeout=int(self.timeout_seconds * 1000),
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                    http_status_codes=sorted(RETRYABLE_STATUS_CODES),
                ),
            ),
        )
        config = types.GenerateContentConfig(
            system_instruction=request.system_prompt,
            response_mime_type="application/json",
            response_schema=request.response_schema,
        )
        response = client.models.generate_content(model=self.model, contents=contents, config=config)
        annotate_trace(gemini_calls=1, **_usage_tokens(response))
        return response.text or ""

    def is_transient_error(self, error: Exception) -> bool:
        """Recognize retryable API statuses and transport failures."""
        import httpx
        from google.genai import errors

        if isinstance(error, errors.APIError):
            return error.code in RETRYABLE_STATUS_CODES
        return isinstance(error, httpx.TransportError)
