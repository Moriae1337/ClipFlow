"""Exchange structured model requests with the connected agent without inference I/O."""

import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Condition
from typing import Callable, Optional, cast
from uuid import uuid4

from pydantic import BaseModel

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


MAX_SUBMIT_REJECTIONS = 2  # Then the answer is taken and the stage's own repair ladder runs.


class EditCancelled(RuntimeError):
    """An edit was cancelled before its next publication boundary."""


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds the finite float range")
    return number


@dataclass
class _PendingRequest:
    """Keep one model handoff independent from sibling requests."""

    request: ModelRequest
    repair_hint: Optional[str]
    answer: Optional[str] = None
    published: float = field(default_factory=time.monotonic)
    rejections: int = 0
    viewed: set = field(default_factory=set)  # scene_ids whose card was handed to the agent


class ConnectedModel:
    """Pause model calls until the connected agent submits a validated answer.

    :param timeout_seconds: Maximum wall-clock wait per request, in seconds.
    :param max_requests: Optional lifetime cap on published requests, including repairs.
    :param max_pending: Maximum concurrent handoffs; each has its own deadline and answer.
    """

    name = "codex-mcp"

    def __init__(
        self,
        model: Optional[str] = None,
        timeout_seconds: float = 1800,
        on_change: Optional[Callable[[], None]] = None,
        max_requests: Optional[int] = None,
        max_pending: int = 1,
    ):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Model response deadline must be finite and positive")
        if max_requests is not None and (type(max_requests) is not int or max_requests < 1):
            raise ValueError("Connected request limit must be a positive integer")
        if type(max_pending) is not int or not 1 <= max_pending <= 8:
            raise ValueError("Pending request limit must be an integer from 1 to 8")
        self._max_pending = max_pending
        self._max_requests = max_requests
        self._requests_started = 0
        self.model = model or "connected-agent"
        self.description_cache_enabled = bool(model)
        self.timeout_seconds = timeout_seconds
        self._condition = Condition()
        self._on_change = on_change or (lambda: None)
        self._requests: dict[str, _PendingRequest] = {}
        self._cancelled = False

    @property
    def supports_concurrent_requests(self) -> bool:
        """Report whether this bridge accepts independent simultaneous requests."""
        return self._max_pending > 1

    def generate(self, request: ModelRequest, repair_hint: Optional[str] = None) -> str:
        """Publish one bounded handoff and wait only for its matching answer."""
        with self._condition:
            if self._cancelled:
                raise EditCancelled("Edit cancelled")
            if len(self._requests) >= self._max_pending:
                raise RuntimeError("Connected model pending request limit exhausted")
            if self._max_requests is not None and self._requests_started >= self._max_requests:
                raise RuntimeError("Connected model request limit exhausted")
            self._requests_started += 1
            request_id = uuid4().hex
            pending = _PendingRequest(request, repair_hint)
            self._requests[request_id] = pending
        try:
            self._on_change()
            with self._condition:
                ready = self._condition.wait_for(
                    lambda: self._cancelled or pending.answer is not None, self.timeout_seconds
                )
                if self._cancelled:
                    raise EditCancelled("Edit cancelled")
                if not ready:
                    raise TimeoutError("Connected agent did not answer before the model deadline")
                return cast(str, pending.answer)
        finally:
            with self._condition:
                self._requests.pop(request_id, None)
            self._on_change()

    def pending_ids(self) -> list[str]:
        """List unanswered IDs in publication order without copying evidence."""
        with self._condition:
            if self._cancelled:
                return []
            return [key for key, item in self._requests.items() if item.answer is None]

    def waiting_seconds(self) -> float:
        """Return how long the oldest unanswered request has waited, or 0 when none waits."""
        with self._condition:
            waiting = [item.published for item in self._requests.values() if item.answer is None]
            return 0.0 if self._cancelled or not waiting else time.monotonic() - min(waiting)

    def pending(self, request_id: Optional[str] = None) -> Optional[dict]:
        """Snapshot a named handoff, or the oldest unanswered one for older clients."""
        with self._condition:
            if request_id is None:
                request_id = next(iter(self.pending_ids()), None)
                if request_id is None:
                    return None
            item = self._require_request(request_id)
            request = item.request
            return {
                "request_id": request_id,
                "system_prompt": request.system_prompt,
                "storyboard": deepcopy(request.storyboard),
                "response_schema": cast(type[BaseModel], request.response_schema).model_json_schema(),
                "repair_hint": item.repair_hint,
                "scene_cards": [
                    {"scene_id": card.candidate_index, "mime_type": card.mime_type}
                    for card in sorted(request.scene_cards, key=lambda card: card.candidate_index)
                ],
            }

    def _require_request(self, request_id: str) -> _PendingRequest:
        item = self._requests.get(request_id)
        if item is None or item.answer is not None or self._cancelled:
            raise ValueError("Unknown, stale, or already answered model request")
        return item

    def pending_id(self) -> Optional[str]:
        """Return the oldest unanswered ID for the sequential client protocol."""
        return next(iter(self.pending_ids()), None)

    def response_cards(self, request_id: str) -> list[SceneCard]:
        """Read cards in scene order without counting them as included in a response."""
        with self._condition:
            cards = self._require_request(request_id).request.scene_cards
            return sorted(cards, key=lambda card: card.candidate_index)

    def record_included(self, included: dict[str, list[int]]) -> None:
        """Count the images in a completed tool response together, after all size checks."""
        with self._condition:
            updates = [(self._require_request(key), ids) for key, ids in included.items()]
            for item, ids in updates:
                item.viewed.update(ids)

    def card(self, request_id: str, scene_id: int) -> SceneCard:
        """Return evidence only from the named unanswered request."""
        with self._condition:
            item = self._require_request(request_id)
            for card in item.request.scene_cards:
                if card.candidate_index == scene_id:
                    item.viewed.add(scene_id)
                    return card
            raise ValueError("Unknown scene card for this request")

    def submit(self, request_id: str, response: str) -> None:
        """Validate and deliver an answer once; a rejected answer stays pending for a fix.

        :raises ValueError: Invalid JSON or schema, scene cards never handed out, or problems found by
            the request's answer check.
        """
        with self._condition:
            item = self._require_request(request_id)
            payload = json.loads(response, parse_constant=_reject_constant, parse_float=_finite_float)
            item.request.response_schema.model_validate(payload)
            unseen = {card.candidate_index for card in item.request.scene_cards} - item.viewed
            if unseen:
                # Live 583d: three outlines answered by scripts from text alone; no card was ever opened.
                raise ValueError(
                    f"This request has {len(unseen)} scene cards you have not viewed. Call get_model_request "
                    "or get_model_requests for it, look at them, then submit again."
                )
            check = item.request.answer_check if item.rejections < MAX_SUBMIT_REJECTIONS else None
        # Live 2ab98f79, a3b67f56: semantic errors surfaced only after submit, costing a new request each.
        problems = check(response) if check else []  # Outside the lock: sibling requests stay free.
        with self._condition:
            if self._requests.get(request_id) is not item:
                raise ValueError("Unknown, stale, or already answered model request")
            item = self._require_request(request_id)
            if problems:
                item.rejections += 1
                raise ValueError(
                    "Answer rejected; fix this and submit again for the same request_id: " + "; ".join(problems)
                )
            item.answer = response
            self._condition.notify_all()
        self._on_change()

    def cancel(self) -> None:
        """Wake pending and future model calls with cooperative cancellation."""
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()
        self._on_change()
