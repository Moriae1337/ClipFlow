"""Anthropic Claude Messages API adapter."""

import base64
import json
from typing import Any, Optional, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request as HttpRequest
from urllib.request import urlopen

from pydantic import BaseModel

from clipflow.contracts.inference import DirectorRequest
from clipflow.planning.adapters.base import DirectorProvider
from clipflow.planning.adapters.constants import RETRYABLE_STATUS_CODES
from clipflow.planning.adapters.schemas import _anthropic_schema
from clipflow.tracing import annotate_trace


def _build_body(request: DirectorRequest, model: str, repair_hint: Optional[str]) -> dict[str, Any]:
    """Build the exact provider payload without performing I/O."""
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": ((repair_hint + "\n") if repair_hint else "")
            + "Storyboard metadata:\n"
            + json.dumps(request.storyboard, ensure_ascii=False)
            + "\nThe following labelled images are the scene cards.",
        }
    ]
    for card in sorted(request.scene_cards, key=lambda item: item.candidate_index):
        content.extend(
            [
                {"type": "text", "text": f"SCENE_CARD scene_id={card.candidate_index}"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": card.mime_type,
                        "data": base64.b64encode(card.image_bytes).decode("ascii"),
                    },
                },
            ]
        )

    body = {
        "model": model,
        "max_tokens": 16000,
        "system": request.system_prompt,
        "messages": [{"role": "user", "content": content}],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": _anthropic_schema(
                    cast(type[BaseModel], request.response_schema).model_json_schema()
                ),
            }
        },
    }
    return body


def _response_text(result: dict[str, Any]) -> str:
    """Extract provider text or retain the existing missing-output error."""
    for item in result.get("content", []):
        if item.get("type") == "text":
            return item.get("text", "")
    raise RuntimeError("Anthropic response did not contain text output.")


class AnthropicDirectorProvider(DirectorProvider):
    """Use Claude vision and constrained JSON output for scene selection."""

    name = "anthropic"
    supports_concurrent_requests = True
    default_model = "claude-sonnet-5"
    api_key_env = "ANTHROPIC_API_KEY"

    def _generate_once(self, request: DirectorRequest, repair_hint: Optional[str]) -> str:
        """Make one structured request with scene cards ordered by candidate index."""
        if not self.api_key:
            raise ValueError("Anthropic API key is required. Pass api_key or set ANTHROPIC_API_KEY.")

        body = _build_body(request, self.model, repair_hint)
        http_request = HttpRequest(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(http_request, timeout=self.timeout_seconds) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            if error.code in RETRYABLE_STATUS_CODES:
                raise
            raise RuntimeError(
                f"Anthropic request failed ({error.code}): {error.read().decode('utf-8', errors='replace')}"
            ) from error

        usage = result.get("usage", {})
        annotate_trace(
            anthropic_calls=1,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )
        return _response_text(result)

    def is_transient_error(self, error: Exception) -> bool:
        """Recognize retryable HTTP statuses and URL transport failures."""
        if isinstance(error, HTTPError):
            return error.code in RETRYABLE_STATUS_CODES
        return isinstance(error, URLError)
