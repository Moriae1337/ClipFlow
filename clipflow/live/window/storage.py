"""Run storage maintenance only when Live has no interactive work."""

import logging
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Callable, Optional

from PySide6.QtCore import QThread, QTimer

from clipflow.live.edits.versions import compact, materialize
from clipflow.live.window.player.playback import frame_for
from clipflow.live.window.ui.widgets import Background

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

logger = logging.getLogger(__name__)


class LiveStorage:
    """Debounce maintenance separately from user-requested opens and frame decoding."""

    def __init__(self, window: "LiveWindow") -> None:
        self.window = window
        self.read = Background(skip_stale=True)
        self.write = Background(skip_stale=True)
        self.write.pool.setThreadPriority(QThread.Priority.LowestPriority)
        self.stop = Event()
        self._prime_stop = Event()
        self._target: Optional[Path] = None
        self.idle = QTimer(window)
        self.idle.setSingleShot(True)
        self.idle.setInterval(4000)
        self.idle.timeout.connect(self._maintain)
        self.hover = QTimer(window)
        self.hover.setSingleShot(True)
        self.hover.setInterval(120)
        self.hover.timeout.connect(self._warm)
        self.index = -1
        self.dirty = False
        self.last: tuple = ()
        self.closed = False
        window.player.media.playbackStateChanged.connect(lambda _: self.touch())

    def highlight(self, index: int) -> None:
        """Prepare only a deliberate hover, never a fast sweep over the list."""
        self.index = index
        self.hover.start()

    def _warm(self) -> None:
        window = self.window
        if (self.closed or not window.versions.view().isVisible() or window.player.playing()
                or not 0 <= self.index < len(window.items) or self.read.pool.activeThreadCount()):
            return
        path = window.items[self.index]["path"]
        if not path.exists():
            self.touch(changed=True)
            self.read.call("warm", lambda: materialize(path), lambda _: None, logger.warning)

    def touch(self, *, changed: bool = False) -> None:
        """Yield the disk to playback, scrubbing and version changes."""
        self.stop.set()
        self.dirty |= changed
        if self.dirty and not self.closed:
            self.idle.start(4000)

    def _maintain(self) -> None:
        window = self.window
        if self.closed or not self.dirty or len(window.items) < 4:
            return
        if (window.player.playing() or window.player.opening is not None or window.player.stepping is not None
                or window.seek.isSliderDown() or window.comparison.followers or window.project._deleting
                or any(worker.pool.activeThreadCount() for worker in window.readers)):
            self.idle.start()
            return
        folder, viewed = window.session.folder, window.session.viewed
        protected = {window.current["path"]} if window.current else set()
        identity = (folder, viewed, tuple(item["id"] for item in window.items))
        unchanged = identity == self.last
        skipped = any(item["path"] in protected for item in window.items[:-2])
        self.stop = cancel = Event()

        def done(_: object) -> None:
            if not cancel.is_set():
                self.last = identity if unchanged or not skipped else ()
                self.dirty = False

        def failed(reason: str) -> None:
            logger.warning("Live kept full previews: %s", reason)
            if not cancel.is_set():
                self.idle.start(60000)

        def maintain() -> int:
            return compact(folder, viewed, protected=protected, cancelled=cancel.is_set, trim_only=unchanged)

        self.write.call("compact", maintain, done, failed)

    def _cancel_prime(self) -> None:
        self._prime_stop.set()
        self._target = None
        self.window.decoder.cancel("prime")

    def _prime(self, item: dict, at: Optional[float]) -> None:
        """Overlap one paused seek with restore on the same decoder queue as the eventual load."""
        self._cancel_prime()
        self._target = path = item["path"]
        self._prime_stop = stop = Event()
        seconds = self.window.player.selection_time(at)
        load = self.window.session.load

        def decode() -> None:
            clock = load(item["id"], path)
            try:
                if not stop.is_set():
                    clock.pixels(frame_for(clock.times, seconds), cancelled=stop.is_set)
                    if not stop.is_set():
                        self.window.player.retain_decoder(clock)
            except Exception:
                clock.release()
                raise
            finally:
                if stop.is_set():
                    clock.release()

        self.window.decoder.call("prime", decode, lambda _: None, logger.debug)

    def prepare(self, channel: str, item: dict, then: Callable[[], None], *,
                at: Optional[float] = None) -> bool:
        """Keep the current frame visible during a cold open. New requests supersede old ones."""
        self.hover.stop()
        self.touch()
        self.read.cancel(channel)
        path: Path = item["path"]
        if channel == "select" and self._target is not None and self._target != path:
            self._cancel_prime()
        if path.is_file():
            return False
        if channel == "select" and not self.window.player.playing():
            self._prime(item, at)
        self.touch(changed=True)

        def ready(_: object) -> None:
            if item in self.window.items:
                then()

        def failed(reason: str) -> None:
            if channel == "select":
                self._cancel_prime()
            if self.window.current:
                index = self.window.version_index(self.window.current["id"])
                if index is not None:
                    self.window.versions.setCurrentIndex(index)
            self.window.show_message(f"Could not restore this version: {reason}")

        self.read.call(channel, lambda: materialize(path), ready, failed)
        return True

    def reset(self) -> None:
        """Cancel pending work before switching projects or moving reviewed files."""
        self._cancel_prime()
        self.stop.set()
        self.idle.stop()
        self.hover.stop()
        self.dirty = False
        self.read.close(0)

    def close(self) -> None:
        """Stop maintenance and release file handles."""
        self.closed = True
        self.reset()
        self.write.close()
        self.read.close()
