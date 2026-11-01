"""OpenAI Responses API adapter using only Python's standard library."""

import base64
import json
import socket
from typing import Any, Optional, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel

from clipflow.contracts.inference import DirectorRequest
from clipflow.planning.adapters.base import DirectorProvider
from clipflow.planning.adapters.constants import RETRYABLE_STATUS_CODES
from clipflow.planning.adapters.schemas import _strict_schema
from clipflow.tracing import annotate_trace


def _build_body(request: DirectorRequest, model: str, repair_hint: Optional[str]) -> dict[str, Any]:
    """Build the exact provider payload without performing I/O."""
    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": ((repair_hint + "\n") if repair_hint else "")
            + "Storyboard metadata:\n"
            + json.dumps(request.storyboard, ensure_ascii=False)
            + "\nThe following labelled images are scene cards.",
        }
    ]
    for card in sorted(request.scene_cards, key=lambda item: item.candidate_index):
        encoded = base64.b64encode(card.image_bytes).decode("ascii")
        content.extend(
            [
                {"type": "input_text", "text": f"SCENE_CARD scene_id={card.candidate_index}"},
                {
                    "type": "input_image",
                    "image_url": f"data:{card.mime_type};base64,{encoded}",
                    "detail": "high",
                },
            ]
        )

    schema = cast(type[BaseModel], request.response_schema).model_json_schema()
    body = {
        "model": model,
        "instructions": request.system_prompt,
        "input": [{"role": "user", "content": content}],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "director_plan",
                "strict": True,
                "schema": _strict_schema(schema),
            }
        },
    }
    return body


def _response_text(result: dict[str, Any]) -> str:
    """Extract provider text or retain the existing missing-output error."""
    output_text = result.get("output_text")
    if output_text:
        return output_text
    for item in result.get("output", []):
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                return part.get("text", "")
    raise RuntimeError("OpenAI response did not contain output text.")


class OpenAIDirectorProvider(DirectorProvider):
    """Use OpenAI vision models to select scenes from labelled contact sheets."""

    name = "openai"
    supports_concurrent_requests = True
    default_model = "gpt-6-luna"
    api_key_env = "OPENAI_API_KEY"

    def _generate_once(self, request: DirectorRequest, repair_hint: Optional[str]) -> str:
        """Make one structured request with scene cards ordered by candidate index."""
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Pass api_key or set OPENAI_API_KEY.")

        body = _build_body(request, self.model, repair_hint)
        http_request = Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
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
                f"OpenAI request failed ({error.code}): {error.read().decode('utf-8', errors='replace')}"
            ) from error

        usage = result.get("usage", {})
        annotate_trace(
            openai_calls=1,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
        )
        return _response_text(result)

    def is_transient_error(self, error: Exception) -> bool:
        """Recognize retryable HTTP statuses, URL failures and timeouts."""
        if isinstance(error, HTTPError):
            return error.code in RETRYABLE_STATUS_CODES
        return isinstance(error, (URLError, TimeoutError, socket.timeout))
