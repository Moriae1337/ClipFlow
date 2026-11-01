"""Small local performance tracing for ClipFlow runs."""

import contextvars
import json
import logging
import os
import tempfile
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Dict, Generator, List, Optional, TypeVar
from uuid import uuid4

logger = logging.getLogger(__name__)
T = TypeVar("T")
_current_trace: contextvars.ContextVar[Optional["TraceRecorder"]] = contextvars.ContextVar(
    "current_trace", default=None
)


@dataclass
class TraceSpan:
    """One completed timed operation."""

    name: str
    started_at: str
    duration_ms: float = 0.0
    depth: int = 0
    status: str = "ok"
    error: Optional[str] = None
    attributes: Dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    """Collect timed spans for one pipeline execution."""

    def __init__(self, run_name: str) -> None:
        self.run_name = run_name
        self.run_id = uuid4().hex
        self.status = "running"
        self.events: List[Dict[str, Any]] = []
        self.warning_count = 0
        self.error_count = 0
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._started_counter = perf_counter()
        self.spans: List[TraceSpan] = []
        self._active_spans: contextvars.ContextVar[tuple] = contextvars.ContextVar("active_spans", default=())
        self._lock = Lock()

    @contextmanager
    def span(self, name: str) -> Generator[None, None, None]:
        """Record elapsed milliseconds and failure metadata without swallowing errors."""
        stack = self._active_spans.get()
        entry = TraceSpan(name=name, started_at=datetime.now(timezone.utc).isoformat(), depth=len(stack))
        with self._lock:
            self.spans.append(entry)
        token = self._active_spans.set((*stack, entry))
        started = perf_counter()
        logger.debug("START %s", name)
        try:
            yield
        except BaseException as error:
            entry.status = "error"
            entry.error = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._active_spans.reset(token)
            entry.duration_ms = round((perf_counter() - started) * 1000, 2)
            logger.debug(
                "TRACE %s%s | %.2f ms | %s", "  " * entry.depth, entry.name, entry.duration_ms, entry.status
            )

    def annotate(self, **attributes: Any) -> None:
        """Attach JSON-safe metadata to the active span."""
        stack = self._active_spans.get()
        if stack:
            with self._lock:
                stack[-1].attributes.update(attributes)

    def write(self, path: Path) -> Path:
        """Atomically publish trace spans, usage totals and bounded warning events.

        :returns: Absolute path to the trace JSON.
        :raises OSError: If publication or temporary-file cleanup fails.
        """
        requests = [entry for entry in self.spans if entry.name == "provider.request"]
        payload = {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "status": self.status,
            "started_at": self.started_at,
            "total_duration_ms": round((perf_counter() - self._started_counter) * 1000, 2),
            "spans": [asdict(span) for span in self.spans],
            "summary": {
                "provider_attempts": len(requests),
                "provider_failed_attempts": sum(entry.status == "error" for entry in requests),
                "repair_attempts": sum(bool(entry.attributes.get("repair")) for entry in requests),
                "usage": {
                    key: sum(entry.attributes.get(key, 0) for entry in requests)
                    for key in ("input_tokens", "output_tokens", "thinking_tokens", "total_tokens")
                    if any(key in entry.attributes for entry in requests)
                },
                "warnings": self.warning_count,
                "errors": self.error_count,
            },
            "events": self.events,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix="trace-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(payload, output, ensure_ascii=False, indent=2)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return path.resolve()

    def write_safely(self, path: Path) -> None:
        """Diagnostic output must not replace the pipeline's result or exception."""
        try:
            self.write(path)
        except (OSError, TypeError, ValueError):
            logger.exception("Could not save trace to %s", path)


class TraceLogHandler(logging.Handler):
    """Collect bounded Python warning events for the active run."""

    def __init__(self, recorder: TraceRecorder) -> None:
        super().__init__(level=logging.WARNING)
        self.recorder = recorder

    def emit(self, record: logging.LogRecord) -> None:
        """Count warnings/errors and retain bounded events for the active recorder."""
        recorder = _current_trace.get()
        if recorder is not self.recorder:
            return
        stack = recorder._active_spans.get()
        event = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage()[:2000],
            "span": stack[-1].name if stack else None,
        }
        with recorder._lock:
            recorder.warning_count += int(record.levelno == logging.WARNING)
            recorder.error_count += int(record.levelno >= logging.ERROR)
            if len(recorder.events) < 200:
                recorder.events.append(event)


@contextmanager
def trace_run(run_name: str) -> Generator[TraceRecorder, None, None]:
    """Yield an active recorder and restore the prior context/log handler on exit.

    The caller publishes the completed recorder separately.
    """
    recorder = TraceRecorder(run_name)
    token = _current_trace.set(recorder)
    handler = TraceLogHandler(recorder)
    logging.getLogger().addHandler(handler)
    try:
        yield recorder
    except BaseException:
        recorder.status = "error"
        raise
    finally:
        if recorder.status == "running":
            recorder.status = "ok"
        logging.getLogger().removeHandler(handler)
        _current_trace.reset(token)


@contextmanager
def span(name: str) -> Generator[None, None, None]:
    """Time a named operation if a trace is active."""
    recorder = _current_trace.get()
    if recorder is None:
        yield
    else:
        with recorder.span(name):
            yield


def annotate_trace(**attributes: Any) -> None:
    """Attach metadata to the innermost active trace span."""
    recorder = _current_trace.get()
    if recorder is not None:
        recorder.annotate(**attributes)


def submit_with_trace(executor, function, *args, **kwargs) -> Future:
    """Submit work with its own context while retaining the current run and parent span."""
    return executor.submit(contextvars.copy_context().run, function, *args, **kwargs)


def traced(name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Wrap synchronous calls in a named span while preserving function metadata."""

    def decorate(function: Callable[..., T]) -> Callable[..., T]:
        @wraps(function)
        def wrapped(*args: Any, **kwargs: Any) -> T:
            with span(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
