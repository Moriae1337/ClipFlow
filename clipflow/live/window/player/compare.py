"""Show several versions of the edit at once, locked to the main player's moment.

The focused picture is the main player: its sound plays and every key acts on it. The others follow it.
Paused, each one decodes its exact frame for the same time; playing, each runs its own muted player and
is nudged back whenever it drifts by more than a few frames. A version shorter than that moment shows
its last frame, marked as ended.
"""

import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from PySide6.QtCore import QObject, QThreadPool, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QMenu

from clipflow.live.session import ReviewSession
from clipflow.live.window.player.playback import VideoFeed, frame_for
from clipflow.live.window.player.screen import Screen, bgr_image, picture_box
from clipflow.live.window.ui.style import ACCENT, MENU
from clipflow.live.window.ui.widgets import version_label

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

MAX_PICTURES = 4
SEEK_MS = 400  # Further off than this, a follower jumps; a seek shows as a hitch, so it is the last resort.
EASE_MS = 35  # Off by more than this on average, a follower plays slightly faster or slower to catch up.
MAX_EASE = 0.08  # Largest speed change, 8%: not visible as motion, enough to close 80 ms in a second.


class Follower(QObject):
    """One extra picture: a muted version that shows what the main player's moment looks like in it.

    Attributes:
        item: The version shown, as the window's version rows (`id`, `path`, `name`).
    """

    def __init__(self, screen: Screen, session: "ReviewSession", run: Callable, channel: str,
                 pool: QThreadPool) -> None:
        super().__init__()
        self.view, self.session, self.run, self.channel = screen, session, run, channel
        self.item: Optional[dict] = None
        self.length_ms: Optional[int] = None
        self.shown: Optional[float] = None  # Seconds of the exact frame on screen, while paused.
        self.times: Optional[list[float]] = None  # Frame start times, known after the first exact frame.
        self.pending: Optional[int] = None  # Start playback here in ms once the file opens.
        self.loading = False
        self.media = QMediaPlayer(self)  # No audio output: only the focused picture is heard.
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        self.feed = VideoFeed(self.sink, lambda: picture_box(screen), pool)
        self.feed.ready.connect(self.view.show_video)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.durationChanged.connect(lambda ms: setattr(self, "length_ms", ms or None))
        self.heard: tuple[int, float] = (0, 0.0)  # (position ms, when reported) to estimate it between reports.
        self.media.positionChanged.connect(lambda ms: setattr(self, "heard", (ms, time.perf_counter())))
        self.drift = 0.0  # Smoothed ms ahead (+) or behind (-) the main player.

    def show(self, item: dict) -> None:
        """Switch this picture to another version; it catches up on the next `follow`."""
        if self.item is not None and self.item["id"] == item["id"]:
            return
        self.item, self.shown, self.length_ms, self.pending, self.loading = item, None, None, None, False
        self.times = None
        self.feed.drop()
        self.media.setSource(QUrl.fromLocalFile(str(item["path"])))

    def follow(self, seconds: float, playing: bool, speed: float = 1.0) -> None:
        """Show `seconds`: play along with the main player at its `speed`, or decode the exact frame while paused."""
        if self.item is None:
            return
        ms = int(seconds * 1000)
        ended = self.length_ms is not None and ms >= self.length_ms - 20
        if playing and not ended:
            if self.view.still is not None:
                self.view.show_still(None)
            self.view.note = ""
            self.shown = None
            if self.media.mediaStatus() in (QMediaPlayer.MediaStatus.LoadingMedia, QMediaPlayer.MediaStatus.NoMedia):
                self.pending = ms
                return
            if self.media.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
                self.media.setPlaybackRate(speed)
                self.media.setPosition(ms)
                self.media.play()
                self.drift = 0.0
            else:
                self._keep_up(ms, speed)
            if self.times:
                counter = f"F{frame_for(self.times, self.media.position() / 1000)}/{len(self.times)}"
                if counter != self.view.counter:
                    self.view.counter = counter
                    self.view.update()
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
        if self.shown is not None and abs(self.shown - seconds) < 1e-4:
            return
        self.shown = seconds
        self._exact(seconds)

    def _keep_up(self, ms: int, speed: float) -> None:
        """Ease a running follower back to `ms`; positions are reported every few frames, so estimate."""
        heard, when = self.heard
        now = heard + (time.perf_counter() - when) * 1000 * self.media.playbackRate()
        off = now - ms
        if abs(off) > SEEK_MS:
            self.media.setPosition(ms)
            self.media.setPlaybackRate(speed)
            self.drift = 0.0
            return
        self.drift += (off - self.drift) * 0.2
        if abs(self.drift) > EASE_MS:
            rate = speed * (1.0 - max(-MAX_EASE, min(MAX_EASE, self.drift / 1000)))
        else:
            rate = speed
        if abs(rate - self.media.playbackRate()) > 0.005:
            self.media.setPlaybackRate(rate)

    def _exact(self, seconds: float) -> None:
        item, session = self.item, self.session

        def work():
            clock = session.load(item["id"], item["path"])
            index = frame_for(clock.times, seconds)
            ended = seconds >= clock.duration - 1e-3
            return bgr_image(clock.pixels(index)), index, clock.times, ended

        def shown(result):
            image, index, times, ended = result
            if self.item is not item:
                return
            self.times = times
            self.view.show_still(image)
            self.view.counter = f"F{index}/{len(times)}"
            self.view.note = f"ended at {times[-1]:.2f}s" if ended else ""
            self.view.update()

        self.run(self.channel, work, shown)

    def _status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        elif status == QMediaPlayer.MediaStatus.LoadedMedia and self.loading and self.pending is not None:
            ms = self.pending
            self.pending, self.loading = None, False
            self.media.setPosition(ms)
            self.media.play()

    def stop(self) -> None:
        """Stop playing and release the video."""
        self.item = None  # A frame still being decoded must not reach the closed picture.
        self.media.stop()
        self.media.setSource(QUrl())


class Comparison:
    """Up to four versions on the window's stage: which pictures are open, their places and the wipe.

    Attributes:
        order: Every picture in reading order; the window's main screen is one of them.
    """

    def __init__(self, window: "LiveWindow") -> None:
        self.window = window
        self.followers: list[Follower] = []  # The other pictures, left to right.
        self.order: list[Screen] = [window.view]
        self.wiping = False
        self.wire(window.view)

    def wire(self, screen: Screen) -> None:
        """Connect one picture's zoom, clicks and version menu to the comparison."""
        screen.viewed.connect(lambda: self._link_view(screen))
        screen.clicked.connect(lambda: self.focus(self.order.index(screen)) if screen in self.order else None)
        screen.tag_clicked.connect(lambda: self._version_menu(screen))
        screen.enlarged.connect(lambda: self.window.full.toggle())

    def _link_view(self, source: Screen) -> None:
        """Zoom and pan are shared, so the same detail is compared in every version."""
        for screen in self.order:
            if screen is not source:
                screen.match_view(source)
        if self.window.view.other is not None:
            self.window.view.update()

    def toggle(self) -> None:
        """Open the previous version beside this one, or go back to a single picture."""
        if self.followers:
            self.end()
            return
        index = self.window.version_index(self.window.current and self.window.current["id"])
        if index is None or len(self.window.items) < 2:
            self.window.show_message("Compare needs two versions.")
            return
        other = index - 1 if index > 0 else index + 1
        self._add_follower(self.window.items[other], before=other < index)
        self.window.show_message("Compare: click a picture or press 1-4 to hear it; W wipes; C closes.")

    def shows(self, older: dict, newer: dict) -> bool:
        """Whether exactly these two versions are on screen."""
        return (len(self.followers) == 1 and self.followers[0].item == older
                and bool(self.window.current) and self.window.current["id"] == newer["id"])

    def beside(self, older: dict) -> None:
        """Put an older version to the left of the one on screen."""
        self._add_follower(older, before=True)
        older_index, index = (self.window.version_index(row["id"]) for row in (older, self.window.current))
        self.window.show_message(f"{version_label(older_index)} with the note, {version_label(index)} now. "
                                 "W wipes, C closes.")

    def add(self) -> None:
        """Add the next version not on screen yet, up to four pictures."""
        if not self.followers:
            self.toggle()
            return
        if len(self.order) >= MAX_PICTURES:
            self.window.show_message(f"Up to {MAX_PICTURES} pictures.")
            return
        shown = {self.window.current["id"]} | {f.item["id"] for f in self.followers if f.item}
        spare = next((row for row in reversed(self.window.items) if row["id"] not in shown), None)
        if spare is None:
            self.window.show_message("Every version is on screen.")
            return
        if self.wiping:
            self.toggle_wipe()
        self._add_follower(spare)

    def _add_follower(self, item: dict, before: bool = False) -> None:
        if self.window.storage.prepare("add", item, lambda: self._add_follower(item, before)):
            return
        screen = Screen()
        screen.hint = "loading..."
        self.wire(screen)
        follower = Follower(screen, self.window.session, self.window.run_job, f"compare-{id(screen)}",
                            self.window.player.video_pool)
        self.followers.append(follower)
        if before:
            self.order.insert(self.order.index(self.window.view), screen)
        else:
            self.order.append(screen)
        follower.show(item)
        screen.match_view(self.window.view)
        self._lay_out()
        self.sync()

    def _follower(self, screen: Screen) -> Optional[Follower]:
        return next((f for f in self.followers if f.view is screen), None)

    def close(self, screen: Screen) -> None:
        """Take one picture out of the comparison."""
        follower = self._follower(screen)
        if follower is None:
            return
        follower.stop()
        self.followers.remove(follower)
        self.order.remove(screen)
        screen.setParent(None)
        screen.deleteLater()
        if not self.followers:
            self.end()
        else:
            self._lay_out()

    def end(self) -> None:
        """Go back to the main picture alone."""
        self.window.storage.read.cancel("add")
        self.window.storage.touch(changed=True)
        if self.wiping:
            self.toggle_wipe()
        for follower in self.followers:
            follower.stop()
            follower.view.setParent(None)
            follower.view.deleteLater()
        self.followers.clear()
        self.order = [self.window.view]
        self._lay_out()
        self.window.show_message("Single picture.")

    def sync(self) -> None:
        """Move every other picture to the main player's moment."""
        if not self.followers or not self.window.meta:
            return
        playing = self.window.player.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        times = self.window.player.frame_times()
        if playing:
            seconds = self.window.player.media.position() / 1000
        else:
            seconds = times[max(0, min(len(times) - 1, self.window.player.frame))]
        # A shorter focused version stops at its end; the others keep the moment the user was at.
        ended = not playing and self.window.player.frame >= len(times) - 1 and self.window.player.at > times[-1] + 1e-3
        if ended:
            seconds = self.window.player.at
        note = f"ended at {times[-1]:.2f}s" if ended else ""
        if self.window.view.note != note:
            self.window.view.note = note
            self.window.view.update()
        for follower in self.followers:
            follower.follow(seconds, playing, self.window.speed.rate)

    def _lay_out(self) -> None:
        """Side by side for two, a 2x2 grid for three or four, or one picture when wiping."""
        while self.window.grid.count():
            self.window.grid.takeAt(0)
        compare = len(self.order) > 1
        shown = [self.window.view] if self.wiping else self.order
        columns = 1 if len(shown) == 1 else 2
        for position, screen in enumerate(shown):
            self.window.grid.addWidget(screen, position // columns, position % columns)
            screen.show()
        for screen in self.order:
            if screen not in shown:
                screen.hide()
        for column in range(2):
            self.window.grid.setColumnStretch(column, 1 if column < columns else 0)
        for row in range(2):
            self.window.grid.setRowStretch(row, 1 if row < (len(shown) + columns - 1) // columns else 0)
        self.label()
        self.window.compare.setStyleSheet(f"color: {ACCENT}; border-bottom: 2px solid {ACCENT};" if compare else "")

    def label(self) -> None:
        """Number every picture and name its version while several are open."""
        compare = len(self.order) > 1
        for number, screen in enumerate(self.order, 1):
            follower = self._follower(screen)
            item = self.window.current if screen is self.window.view else follower and follower.item
            index = self.window.version_index(item["id"] if item else None)
            screen.tag = f"{number}  {version_label(index)}" if compare and index is not None else ""
            border = self.window.wallpaper.look.color if screen is self.window.view else "#3A4144"
            screen.framed = border if compare and not self.wiping else None
            if screen is self.window.view:
                screen.note = ""
                screen.counter = self.window.counter.text() if compare else ""
            screen.update()
        if self.wiping and self.followers:
            partner = self.followers[0]
            index = self.window.version_index(partner.item["id"] if partner.item else None)
            self.window.view.other_tag = f"{version_label(index)}  {partner.view.counter}" if index is not None else ""
            self.window.view.update()

    def toggle_wipe(self) -> None:
        """Overlay the first other version on the focused one, split by a draggable line."""
        if not self.wiping and len(self.order) != 2:
            self.window.show_message("Wipe compares two pictures: press C first." if len(self.order) < 2
                              else "Wipe compares two pictures: close the others first.")
            return
        self.wiping = not self.wiping
        partner = self.followers[0].view
        if self.wiping:
            self.window.view.other = partner
            self.window.view.split = 0.5
            partner.changed.connect(self.label)
        else:
            self.window.view.other = None
            self.window.view.unsetCursor()
            try:
                partner.changed.disconnect(self.label)
            except (RuntimeError, TypeError):
                pass
        self._lay_out()
        self.window.show_message("Wipe: drag the line. W goes back to side by side." if self.wiping else "Side by side.")

    def focus(self, position: int) -> None:
        """Make picture `position` (0-based) the main player: its sound, Tab, notes and keys."""
        if position >= len(self.order):
            return
        screen = self.order[position]
        follower = self._follower(screen)
        if follower is None:
            return
        target, previous = follower.item, self.window.current
        index = self.window.version_index(target["id"] if target else None)
        if index is None or previous is None:
            return
        # Swap places so each version stays where it was on screen; only the focus frame moves.
        main_at = self.order.index(self.window.view)
        self.order[main_at], self.order[position] = screen, self.window.view
        follower.show(previous)
        self.window.pick_version(index)
        self._lay_out()

    def _version_menu(self, screen: Screen) -> None:
        """The tag on each picture opens a list of versions, plus add and close."""
        menu = QMenu(self.window)
        menu.setStyleSheet(MENU)
        follower = self._follower(screen)
        current: Any = self.window.current if screen is self.window.view else follower and follower.item
        for index, row in enumerate(self.window.items):
            action = menu.addAction(f"{version_label(index)}  -  {row['name']}")
            action.setCheckable(True)
            action.setChecked(bool(current) and row["id"] == current["id"])
            action.triggered.connect(lambda _=False, i=index, s=screen: self._show_version_in(s, i))
        menu.addSeparator()
        if len(self.order) < MAX_PICTURES:
            menu.addAction("Add a picture  (Shift+C)").triggered.connect(self.add)
        if follower is not None:
            menu.addAction("Close this picture").triggered.connect(lambda: self.close(screen))
        menu.addAction("Back to one picture  (C)").triggered.connect(self.end)
        menu.exec(screen.mapToGlobal(screen.tag_rect.bottomLeft().toPoint()))
        self.window.setFocus()

    def _show_version_in(self, screen: Screen, index: int) -> None:
        if screen is self.window.view:
            self.window.pick_version(index)
            return
        if follower := self._follower(screen):
            item = self.window.items[index]
            if self.window.storage.prepare(f"picture-{id(screen)}", item, lambda: self._show_version_in(screen, index)):
                return
            follower.show(item)
            self.label()
            self.sync()
