"""Authoritative durable run budget ledger and source-context error boundaries."""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional

from clipflow.catalog.cache import catalog_lock
from clipflow.contracts.inference import DirectorRequest
from clipflow.infrastructure.json_io import canonical_json_dumps, write_json_atomic


class ModelBudgetExhaustedError(RuntimeError):
    """Raised when remaining request quota cannot cover a fresh dispatch or wave."""


class ContextBudgetExceededError(ValueError):
    """Raised when a bounded request or compact map exceeds UTF-8 byte limits."""


class OverviewValidationError(ValueError):
    """Raised when model overview output violates bounds or references unknown records."""


class RunRequestLedger:
    """Thread-safe durable request ledger reserving quota before every fresh call."""

    def __init__(
        self,
        ledger_path: Path,
        state: Dict[str, Any],
        *,
        max_requests: int,
        lock_owner: bool = False,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self._state = state
        self.max_requests = max_requests
        self._lock_owner = lock_owner
        self._lock = threading.Lock()

    @classmethod
    @contextmanager
    def open(
        cls,
        ledger_path: Path,
        *,
        identity: Dict[str, Any],
        max_requests: int,
    ) -> Iterator["RunRequestLedger"]:
        """Load or initialize a locked durable ledger without mutating prior inputs."""
        if type(max_requests) is not int or max_requests < 0:
            raise ValueError("max_requests must be a nonnegative integer")
        path = Path(ledger_path)
        if path.is_symlink() or path.suffix.lower() != ".json":
            raise ValueError("Run ledger path must be a non-symlink JSON file")
        clean_identity = json.loads(canonical_json_dumps(identity))
        with catalog_lock(path, "run-ledger"):
            if path.exists():
                state = json.loads(path.read_text(encoding="utf-8"))
                if state.get("version") != 1 or state.get("identity") != clean_identity:
                    raise ValueError("Run ledger identity changed; use a new output")
            else:
                state = {
                    "version": 1,
                    "identity": clean_identity,
                    "requests": [],
                    "cache_hits_by_stage": {},
                }
                write_json_atomic(path, state, ensure_ascii=False, overwrite=False)
            yield cls(path, state, max_requests=max_requests, lock_owner=True)

    @property
    def total_dispatches(self) -> int:
        with self._lock:
            return len(self._state["requests"])

    @property
    def total_cache_hits(self) -> int:
        with self._lock:
            return sum(self._state["cache_hits_by_stage"].values())

    def remaining_requests(self) -> int:
        with self._lock:
            return max(0, self.max_requests - len(self._state["requests"]))

    def require_wave_budget(self, wave_requests: int, *, min_remaining_after: int = 0) -> None:
        """Fail explicitly before starting a wave if quota cannot cover it and tail stages."""
        if type(wave_requests) is not int or wave_requests < 0:
            raise ValueError("wave_requests must be a nonnegative integer")
        if type(min_remaining_after) is not int or min_remaining_after < 0:
            raise ValueError("min_remaining_after must be a nonnegative integer")
        if self.remaining_requests() < wave_requests + min_remaining_after:
            raise ModelBudgetExhaustedError("Insufficient request budget for planned wave")

    def reserve_request(
        self,
        stage: str,
        schema_name: str,
        *,
        revision_id: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> str:
        """Atomically reserve one fresh request slot on disk before invoking a provider."""
        with self._lock:
            used = len(self._state["requests"])
            if used >= self.max_requests:
                raise ModelBudgetExhaustedError("Model request budget exhausted")
            request_id = f"req_{used:05d}"
            self._state["requests"].append(
                {
                    "request_id": request_id,
                    "stage": stage,
                    "schema": schema_name,
                    "status": "reserved",
                    "revision_id": revision_id,
                    "cache_key": cache_key,
                    "error": None,
                }
            )
            write_json_atomic(self.ledger_path, self._state, ensure_ascii=False)
            return request_id

    def complete_request(
        self,
        request_id: str,
        *,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        """Persist final attempt status without releasing consumed budget."""
        if status not in ("succeeded", "failed", "invalid_output"):
            raise ValueError("Invalid ledger completion status")
        with self._lock:
            entry = next((r for r in self._state["requests"] if r["request_id"] == request_id), None)
            if entry is None:
                raise ValueError(f"Unknown request_id: {request_id}")
            entry["status"] = status
            entry["error"] = error[:400] if isinstance(error, str) else None
            write_json_atomic(self.ledger_path, self._state, ensure_ascii=False)

    def record_cache_hit(self, stage: str) -> None:
        """Record a zero-quota cache hit for observability."""
        with self._lock:
            counts = self._state["cache_hits_by_stage"]
            counts[stage] = counts.get(stage, 0) + 1
            write_json_atomic(self.ledger_path, self._state, ensure_ascii=False)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return deepcopy(self._state)

    def provider_for(
        self,
        provider: Any,
        *,
        stage: str,
        revision_id: Optional[str] = None,
        check_cancelled: Optional[Callable[[], None]] = None,
    ) -> Any:
        """Return a provider wrapper that reserves quota atomically before each fresh call."""
        ledger = self
        check = check_cancelled or (lambda: None)

        class _LedgerProvider:
            name = provider.name
            model = provider.model
            supports_concurrent_requests = (
                getattr(provider, "supports_concurrent_requests", False) is True
                and getattr(provider, "attempts", None) is None
            )

            def generate(self, request: DirectorRequest, repair_hint: Optional[str] = None) -> str:
                check()
                request_id = ledger.reserve_request(
                    stage,
                    request.response_schema.__name__,
                    revision_id=revision_id,
                )
                attempts = getattr(provider, "attempts", None)
                if attempts is not None and not self.supports_concurrent_requests:
                    provider.attempts = 1
                try:
                    raw = provider.generate(request, **({"repair_hint": repair_hint} if repair_hint else {}))
                except Exception as exc:
                    ledger.complete_request(request_id, status="failed", error=str(exc))
                    raise
                finally:
                    if attempts is not None and not self.supports_concurrent_requests:
                        provider.attempts = attempts
                ledger.complete_request(request_id, status="succeeded")
                return raw

        return _LedgerProvider()
