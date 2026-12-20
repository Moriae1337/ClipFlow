"""Show several versions of the edit at once, locked to the main player's moment.

The focused picture is the main player: its sound plays and every key acts on it. The others follow it.
Paused, each one decodes its exact frame for the same time; playing, each runs its own muted player and
is nudged back whenever it drifts by more than a few frames. A version shorter than that moment shows
its last frame, marked as ended.
"""

import bisect
import time
from typing import Callable, Optional

from PySide6.QtCore import QObject, QThreadPool, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink

from clipflow.interfaces.commands.live_qt_video import VideoFeed

MAX_PICTURES = 4
SEEK_MS = 400  # Further off than this, a follower jumps; a seek shows as a hitch, so it is the last resort.
EASE_MS = 35  # Off by more than this on average, a follower plays slightly faster or slower to catch up.
MAX_EASE = 0.08  # Largest speed change, 8%: not visible as motion, enough to close 80 ms in a second.


def frame_for(times: list[float], seconds: float) -> int:
    """Index of the frame on screen at ``seconds``: the last one that starts at or before it."""
    return max(0, min(len(times) - 1, bisect.bisect_right(times, seconds + 1e-6) - 1))


class Follower(QObject):
    """One extra picture: a muted version that shows what the main player's moment looks like in it.

    :ivar item: The version shown, as the window's version rows (``id``, ``path``, ``name``).
    """

    def __init__(self, screen, session, run: Callable, decode: Callable, channel: str, pool: QThreadPool):
        super().__init__()
        self.screen, self.session, self.run, self.decode, self.channel = screen, session, run, decode, channel
        self.item: Optional[dict] = None
        self.length_ms: Optional[int] = None
        self.shown: Optional[float] = None  # Seconds of the exact frame on screen, while paused.
        self.times: Optional[list[float]] = None  # Frame start times, known after the first exact frame.
        self.pending: Optional[tuple[int, bool]] = None  # (ms, play) once the file has opened.
        self.loading = False
        self.media = QMediaPlayer(self)  # No audio output: only the focused picture is heard.
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        ratio = screen.devicePixelRatioF
        self.feed = VideoFeed(self.sink, lambda: (max(1, int(screen.width() * ratio() * screen.zoom)),
                                                  max(1, int(screen.height() * ratio() * screen.zoom))), pool)
        self.feed.ready.connect(self.screen.show_video)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.durationChanged.connect(lambda ms: setattr(self, "length_ms", ms or None))
        self.heard: tuple[int, float] = (0, 0.0)  # (position ms, when reported) to estimate it between reports.
        self.media.positionChanged.connect(lambda ms: setattr(self, "heard", (ms, time.perf_counter())))
        self.drift = 0.0  # Smoothed ms ahead (+) or behind (-) the main player.

    def show(self, item: dict):
        """Switch this picture to another version; it catches up on the next :meth:`follow`."""
        if self.item is not None and self.item["id"] == item["id"]:
            return
        self.item, self.shown, self.length_ms, self.pending, self.loading = item, None, None, None, False
        self.times = None
        self.media.setSource(QUrl.fromLocalFile(str(item["path"])))

    def follow(self, seconds: float, playing: bool):
        """Show ``seconds``: play along with the main player, or decode the exact frame while paused."""
        if self.item is None:
            return
        ms = int(seconds * 1000)
        ended = self.length_ms is not None and ms >= self.length_ms - 20
        if playing and not ended:
            if self.screen.still is not None:
                self.screen.show_still(None)
            self.screen.note = ""
            self.shown = None
            if self.media.mediaStatus() in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia):
                self.pending = (ms, True)
                return
            if self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
                self.media.setPlaybackRate(1.0)
                self.media.setPosition(ms)
                self.media.play()
                self.drift = 0.0
            else:
                self._keep_up(ms)
            if self.times:
                counter = f"F{frame_for(self.times, self.media.position() / 1000)}/{len(self.times)}"
                if counter != self.screen.counter:
                    self.screen.counter = counter
                    self.screen.update()
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            self.media.setPlaybackRate(1.0)
        if self.shown is not None and abs(self.shown - seconds) < 1e-4:
            return
        self.shown = seconds
        self._exact(seconds)

    def _keep_up(self, ms: int):
        """Ease a running follower back to ``ms``; positions are reported every few frames, so estimate."""
        heard, when = self.heard
        now = heard + (time.perf_counter() - when) * 1000 * self.media.playbackRate()
        off = now - ms
        if abs(off) > SEEK_MS:
            self.media.setPosition(ms)
            self.media.setPlaybackRate(1.0)
            self.drift = 0.0
            return
        self.drift += (off - self.drift) * 0.2
        if abs(self.drift) > EASE_MS:
            rate = 1.0 - max(-MAX_EASE, min(MAX_EASE, self.drift / 1000))
        else:
            rate = 1.0
        if abs(rate - self.media.playbackRate()) > 0.005:
            self.media.setPlaybackRate(rate)

    def _exact(self, seconds: float):
        item, session, decode = self.item, self.session, self.decode

        def work():
            clock = session.load(item["id"], item["path"])[0]
            index = frame_for(clock.times, seconds)
            ended = seconds >= clock.duration - 1e-3
            return decode(clock.pixels(index)), index, clock.times, ended

        def shown(result):
            image, index, times, ended = result
            if self.item is not item:
                return
            self.times = times
            self.screen.show_still(image)
            self.screen.counter = f"F{index}/{len(times)}"
            self.screen.note = f"ended at {times[-1]:.2f}s" if ended else ""
            self.screen.update()

        self.run(self.channel, work, shown)

    def _status(self, status):
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        elif status == QMediaPlayer.MediaStatus.LoadedMedia and self.loading and self.pending is not None:
            ms, play = self.pending
            self.pending, self.loading = None, False
            self.media.setPosition(ms)
            if play:
                self.media.play()

    def stop(self):
        self.media.stop()
        self.media.setSource(QUrl())
