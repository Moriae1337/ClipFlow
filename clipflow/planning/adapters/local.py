"""OpenAI-compatible local server adapter (LM Studio, Ollama, llama.cpp, vLLM)."""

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
from clipflow.tracing import annotate_trace

# Default ports of LM Studio, Ollama and llama.cpp; any other server needs local_url.
KNOWN_SERVERS = ("http://localhost:1234/v1", "http://localhost:11434/v1", "http://localhost:8080/v1")


def _models(url: str) -> list[str]:
    with urlopen(f"{url}/models", timeout=2) as response:
        return [m["id"] for m in json.loads(response.read().decode("utf-8")).get("data", [])]


def find_local_server(url: Optional[str] = None, model: Optional[str] = None) -> tuple[str, str]:
    """Return a running server and its model; the only loaded model is chosen when none is named.

    :raises ValueError: No server answers, or several models are loaded and none is named.
    """
    for candidate in [url.rstrip("/")] if url else KNOWN_SERVERS:
        try:
            names = _models(candidate)
        except (URLError, OSError, ValueError):
            continue
        # Embedding models cannot answer chat requests; LM Studio lists them beside the chat model.
        names = [n for n in names if "embed" not in n.lower()]
        if model:
            return candidate, model
        if len(names) == 1:
            return candidate, names[0]
        raise ValueError(f"{candidate} serves {len(names)} models; pass local_model, one of: {', '.join(names)}")
    raise ValueError("No local model server answers; start LM Studio, Ollama or llama.cpp, or pass local_url")


def _strict_schema(schema: Any) -> Any:
    """Adapt Pydantic's schema to the strict subset accepted by local chat servers."""
    if isinstance(schema, list):
        return [_strict_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    result: dict[str, Any] = {key: _strict_schema(value) for key, value in schema.items() if key != "default"}
    if result.get("type") == "object":
        properties = result.get("properties", {})
        result["required"] = list(properties)
        result["additionalProperties"] = False
    return result


def _chat_body(request: DirectorRequest, model: str, repair_hint: Optional[str], strict: bool) -> dict[str, Any]:
    """Build a Chat Completions payload with labelled scene cards.

    :param strict: Ask for the JSON schema; without it the server only promises JSON.
    """
    content: list[dict[str, Any]] = [
        {
            "type": "text",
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
                {"type": "text", "text": f"SCENE_CARD scene_id={card.candidate_index}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{card.mime_type};base64,{encoded}"},
                },
            ]
        )

    schema = cast(type[BaseModel], request.response_schema).model_json_schema()
    fmt = ({"type": "json_schema", "json_schema": {"name": "director_plan", "strict": True,
                                                     "schema": _strict_schema(schema)}}
           if strict else {"type": "json_object"})
    return {
        "model": model,
        "messages": [{"role": "system", "content": request.system_prompt},
                     {"role": "user", "content": content}],
        "response_format": fmt,
        "temperature": 0.2,
    }


class LocalDirectorProvider(DirectorProvider):
    """Ask a local OpenAI-compatible server (LM Studio, Ollama, llama.cpp, vLLM)."""

    name = "local"
    supports_concurrent_requests = True
    # A small GPU answers one image batch in minutes, and queued requests wait their turn.
    timeout_seconds = 900.0

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 url: Optional[str] = None, **kwargs):
        self.url, found = find_local_server(url, model)
        self.api_key = api_key
        super().__init__(model=found, **kwargs)

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(f"{self.url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                      headers=headers, method="POST")
        with urlopen(req, timeout=self.timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))

    def _generate_once(self, request: DirectorRequest, repair_hint: Optional[str]) -> str:
        """Ask with the schema; a server that rejects it gets plain JSON mode, validated downstream as usual."""
        try:
            result = self._post(_chat_body(request, self.model, repair_hint, strict=True))
        except HTTPError as error:
            if error.code in RETRYABLE_STATUS_CODES:
                raise
            if error.code != 400:
                raise RuntimeError(f"Local model request failed ({error.code}): "
                                   f"{error.read().decode('utf-8', errors='replace')}") from error
            result = self._post(_chat_body(request, self.model, repair_hint, strict=False))
        usage = result.get("usage", {})
        annotate_trace(local_calls=1, input_tokens=usage.get("prompt_tokens", 0),
                       output_tokens=usage.get("completion_tokens", 0))
        choice = (result.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if not text.strip():
            # Live 48f2: an 8192-token context left 1173 tokens, all spent on reasoning, so the answer was empty.
            used = f"{usage.get('prompt_tokens', '?')} prompt + {usage.get('completion_tokens', '?')} answer tokens"
            raise RuntimeError(f"Local model returned no answer ({choice.get('finish_reason')}, {used}); "
                               "load it with a longer context length")
        return text

    def is_transient_error(self, error: Exception) -> bool:
        """Retry busy-server statuses, refused connections and timeouts."""
        if isinstance(error, HTTPError):
            return error.code in RETRYABLE_STATUS_CODES
        return isinstance(error, (URLError, TimeoutError, socket.timeout))
