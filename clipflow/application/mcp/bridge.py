"""Exchange structured model requests with the connected agent without inference I/O."""

import json
import math
from copy import deepcopy
from threading import Condition
from typing import Callable, Optional, cast
from uuid import uuid4

from pydantic import BaseModel

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


class EditCancelled(RuntimeError):
    """An edit was cancelled before its next publication boundary."""


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds the finite float range")
    return number


class ConnectedModel:
    """Pause model calls until the connected agent submits a validated answer.

    :param timeout_seconds: Maximum wall-clock wait per request, in seconds.
    :param max_requests: Optional lifetime cap on published requests, including repairs.
    """

    name = "codex-mcp"

    def __init__(
        self,
        model: Optional[str] = None,
        timeout_seconds: float = 1800,
        on_change: Optional[Callable[[], None]] = None,
        max_requests: Optional[int] = None,
    ):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Model response deadline must be finite and positive")
        if max_requests is not None and (type(max_requests) is not int or max_requests < 1):
            raise ValueError("Connected request limit must be a positive integer")
        self._max_requests = max_requests
        self._requests_started = 0
        self.model = model or "connected-agent"
        self.description_cache_enabled = bool(model)
        self.timeout_seconds = timeout_seconds
        self._condition = Condition()
        self._on_change = on_change or (lambda: None)
        self._request: Optional[ModelRequest] = None
        self._request_id: Optional[str] = None
        self._repair_hint: Optional[str] = None
        self._answer: Optional[str] = None
        self._cancelled = False

    def generate(self, request: ModelRequest, repair_hint: Optional[str] = None) -> str:
        """Publish one request and wait for its answer, cancellation, or deadline."""
        with self._condition:
            if self._cancelled:
                raise EditCancelled("Edit cancelled")
            if self._request is not None:
                raise RuntimeError("A model request is already pending")
            if self._max_requests is not None and self._requests_started >= self._max_requests:
                raise RuntimeError("Connected model request limit exhausted")
            self._requests_started += 1
            self._request = request
            self._request_id = uuid4().hex
            self._repair_hint = repair_hint
            self._answer = None
        # Never call job notifications while holding the bridge lock.
        self._on_change()
        try:
            with self._condition:
                ready = self._condition.wait_for(
                    lambda: self._cancelled or self._answer is not None, self.timeout_seconds
                )
                if self._cancelled:
                    raise EditCancelled("Edit cancelled")
                if not ready:
                    raise TimeoutError("Connected agent did not answer before the model deadline")
                return cast(str, self._answer)
        finally:
            with self._condition:
                self._request = None
                self._request_id = None
                self._answer = None
            self._on_change()

    def pending(self) -> Optional[dict]:
        """Return an isolated snapshot of the unanswered request and card inventory."""
        with self._condition:
            if self._request is None or self._answer is not None or self._cancelled:
                return None
            return {
                "request_id": self._request_id,
                "system_prompt": self._request.system_prompt,
                "storyboard": deepcopy(self._request.storyboard),
                "response_schema": cast(type[BaseModel], self._request.response_schema).model_json_schema(),
                "repair_hint": self._repair_hint,
                "scene_cards": [
                    {"scene_id": card.candidate_index, "mime_type": card.mime_type}
                    for card in sorted(self._request.scene_cards, key=lambda card: card.candidate_index)
                ],
            }

    def _require_request(self, request_id: str):
        if (
            self._request is None
            or self._request_id != request_id
            or self._answer is not None
            or self._cancelled
        ):
            raise ValueError("Unknown, stale, or already answered model request")
        return self._request

    def pending_id(self) -> Optional[str]:
        """Return an unanswered request ID without copying its visual metadata."""
        with self._condition:
            return (
                self._request_id
                if self._request is not None and self._answer is None and not self._cancelled
                else None
            )

    def card(self, request_id: str, scene_id: int) -> SceneCard:
        """Return evidence only from the named pending request."""
        with self._condition:
            request = self._require_request(request_id)
            for card in request.scene_cards:
                if card.candidate_index == scene_id:
                    return card
            raise ValueError("Unknown scene card for this request")

    def submit(self, request_id: str, response: str) -> None:
        """Accept schema-valid JSON once; semantic checks remain in the pipeline."""
        with self._condition:
            request = self._require_request(request_id)
            payload = json.loads(response, parse_constant=_reject_constant, parse_float=_finite_float)
            request.response_schema.model_validate(payload)
            self._answer = response
            self._condition.notify_all()
        self._on_change()

    def cancel(self) -> None:
        """Wake pending and future model calls with cooperative cancellation."""
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()
        self._on_change()
