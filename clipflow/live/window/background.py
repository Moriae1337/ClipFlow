"""Run slow work off the UI thread."""

from typing import Any, Callable

from PySide6.QtCore import QObject, QThreadPool, Signal


class Background(QObject):
    """Run jobs serially and deliver only the latest answer per channel on the UI thread."""

    finished = Signal(str, int, object)

    def __init__(self, *, skip_stale: bool = False):
        super().__init__()
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)
        self.finished.connect(self._done)
        self.skip_stale = skip_stale
        self.seq = 0
        self.handlers: dict[str, tuple[int, Callable, Callable]] = {}

    def call(self, channel: str, work: Callable[[], object], then: Callable[[Any], object],
             failed: Callable[[str], None]) -> None:
        self.seq += 1
        seq = self.seq
        self.handlers[channel] = seq, then, failed

        def run():
            # A superseded seek can be skipped. Panel requests may still need to save changes.
            if self.skip_stale and self.handlers.get(channel, (None,))[0] != seq:
                return
            try:
                result = work()
            except Exception as exc:
                result = exc
            self.finished.emit(channel, seq, result)

        self.pool.start(run)

    def _done(self, channel, seq, result):
        current = self.handlers.get(channel)
        if not current or current[0] != seq:
            return
        _, then, failed = self.handlers.pop(channel)
        if isinstance(result, Exception):
            failed(str(result)[:240] or type(result).__name__)
        else:
            then(result)

    def cancel(self, channel: str):
        """Ignore pending answers for this channel."""
        self.handlers.pop(channel, None)

    def close(self, timeout_ms: int = 3000):
        self.handlers.clear()
        self.pool.clear()
        self.pool.waitForDone(timeout_ms)
