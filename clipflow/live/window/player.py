"""Playback of the version on screen: exact frames, the seek position, and the looped In/Out range."""

import bisect
from typing import Optional

from PySide6.QtCore import QObject, QThreadPool, QTimer, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink

from clipflow.live.window.panels.media_preview import SystemAudioOutput
from clipflow.live.window.playback import VideoFeed
from clipflow.live.window.screen import bgr_image, picture_box
from clipflow.live.window.widgets import AMBER, TEXT


def _elapsed(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60}:{minutes % 60:02d}:{second:02d}"
    return f"{minutes:02d}:{second:02d}"


class Player(QObject):
    """Play the window's current version and keep its frame, range and loop.

    Attributes:
        at: Seconds kept across versions, so a new render opens at the same moment.
        carry: Range and loop, in seconds, taken to the next version.
        frame: Index of the frame on screen.
        jump_at: Seconds whose exact frame is shown once a version opened while paused has loaded.
        opening: (ms, playing) to apply once a new file has loaded.
        range: In and Out frames.
        settling: Position in ms that the rail holds until a newly opened version reaches it.
        stepping: A frame being decoded; the playback position must not override it.
    """

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._fixed_clock: tuple[float, list[float]] = (1.0, [])
        self._active_clock = None
        self._retire = QTimer(self)
        self._retire.setSingleShot(True)
        self._retire.setInterval(1500)
        self._retire.timeout.connect(self._release_decoder)
        self.frame = 0
        self.at = 0.0
        self.settling: Optional[int] = None
        self.opening: Optional[tuple[int, bool]] = None
        self.loading = False
        self.stepping: Optional[int] = None
        self.jump_at: Optional[float] = None
        self.range: list[Optional[int]] = [None, None]
        self.looping = False
        self.carry: Optional[tuple[float, float, bool]] = None
        self.media = QMediaPlayer(self)
        self.audio = SystemAudioOutput(self)
        self.audio.setVolume(0.5)
        self.media.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        self.video_pool = QThreadPool()
        self.video_pool.setMaxThreadCount(4)  # One conversion per picture at a time.
        self.loops = QTimer()
        self.loops.setInterval(15)

    def connect_view(self):
        """Follow the player's signals once the window has its picture and controls."""
        view = self.window.view
        self.feed = VideoFeed(self.sink, lambda: picture_box(view), self.video_pool)
        self.feed.ready.connect(self._show_video)
        self.window.speed.changed.connect(self.media.setPlaybackRate)
        self.media.positionChanged.connect(self.update_position)
        self.media.durationChanged.connect(self._duration)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.errorOccurred.connect(self._failed)
        self.loops.timeout.connect(self._loop_tick)

    def _show_video(self, image):
        # The media backend can send frame zero before a paused seek reaches the requested frame.
        if self.stepping is None and (self.jump_at is None or self.playing()):
            self.window.view.show_video(image)

    def _release_decoder(self):
        """Return the stepping decoder's buffers after playback has resumed."""
        def release():
            if self._active_clock is not None:
                self._active_clock.release()
                self._active_clock = None

        # Serialize with exact seeks and prefetch on the same worker.
        self.window.run_job("retire", release, lambda _: None)

    def stop(self):
        self._retire.stop()
        self.loops.stop()
        self.media.stop()
        self.video_pool.clear()

    def leave_version(self, at: Optional[float]):
        """Remember the moment the next version opens at: `at` seconds, or the one on screen."""
        if self.opening is not None:
            pass  # The previous version has not opened yet: keep the moment it was opened at.
        elif self.window.current and self.window.meta:
            # Paused or stepped, the moment is the shown frame's own time, so the next version lands on it exactly.
            times = self.frame_times()
            frame = max(0, min(len(times) - 1, self.frame))
            shown = times[frame] if times and not self.playing() else self.media.position() / 1000
            # A shorter version clamps the moment to its last frame. Unless the user moved since, keep the
            # moment they were at, so passing through a short version does not lose it.
            end = times[-1] if times else 0.0
            if not (self.at > end and abs(shown - end) < 0.1):
                self.at = shown
        if at is not None:
            self.at = at
        self.jump_at = self.at if not self.playing() and (self.window.current or at is not None) else None

    def open(self, path, playing: bool):
        """Load `path` at the remembered moment and play it or stay paused there."""
        ms = int(self.at * 1000)
        self.settle(ms if self.at > 0 else None)
        if not self.window.seek.isSliderDown():
            self._place_rail(ms)  # The rail goes to the new moment at once, not after the version has opened.
        # A seek or play() sent before the file has opened can be dropped, and playback then starts near 0;
        # _status repeats both once the media reports it is loaded.
        self.opening, self.loading = (ms, playing), False
        self.feed.drop()
        self.media.setSource(QUrl.fromLocalFile(str(path)))
        self.media.setPosition(ms)
        if not playing:
            self.media.pause()  # Paused media still shows its first decoded frame.

    def close(self):
        self.media.stop()
        self.media.setSource(QUrl())

    def restore_range(self):
        """Apply the range and loop carried over from the previous version."""
        if not self.carry:
            return
        first, last, looping = self.carry
        self.carry = None
        self.range = [self.frame_at(first), self.frame_at(last)]
        self.window.show_message(f"IN F{self.range[0]}  OUT F{self.range[1]}")
        if looping:
            self.looping = True
            self.window.loop.setText("looping")
            self.loops.start()

    def show_opened(self):
        """Show the exact frame a version was opened at, unless it plays."""
        if self.jump_at is not None and not self.playing():
            self.show_frame(self.frame_at(self.jump_at))
        self.jump_at = None  # Play pressed while the version opened: the paused jump no longer applies.
        self.update_position(self.media.position())

    def frame_times(self) -> list[float]:
        meta = self.window.meta or {}
        if meta.get("times"):
            return meta["times"]
        fps, count = meta.get("fps") or 1, meta.get("count") or 0
        rate, times = self._fixed_clock
        if rate != fps or len(times) != count:
            times = [i / fps for i in range(count)]
            self._fixed_clock = fps, times
        return times

    def frame_at(self, seconds: float) -> int:
        times = self.frame_times()
        if not times:
            return 0
        return max(0, min(len(times) - 1, bisect.bisect_right(times, seconds + 1e-6) - 1))

    def _duration(self, ms: int):
        self.window.seek.blockSignals(True)
        self.window.seek.setRange(0, max(0, ms))
        if self.settling is not None:
            self.window.seek.setValue(self.settling)  # A new range must not drag the handle to the start.
        self.window.seek.blockSignals(False)

    def settle(self, ms: Optional[int]):
        """Hold the rail and frame counter at `ms` until the newly opened version reaches it."""
        self.settling = ms
        if ms is not None:
            QTimer.singleShot(3000, lambda: self.settling == ms and self.settle(None))

    def update_position(self, ms: int):
        if self.settling is not None:
            if abs(ms - self.settling) > 80:
                return  # A freshly opened file reports 0 before it seeks; that is not a real position.
            self.settling = None
        if self.window.view.still is None and self.stepping is None:
            self.frame = self.frame_at(ms / 1000)
        if not self.window.seek.isSliderDown():
            times = self.frame_times()
            if not self.playing() and times and self.window.meta:
                # Paused, the rail sits on the shown frame's time, not the decoder's nearby position.
                ms = int(times[max(0, min(len(times) - 1, self.frame))] * 1000)
            self._place_rail(ms)
        self.show_clock()

    def _place_rail(self, ms: int):
        """Move the seek handle without reporting it as the user's own move."""
        self.window.seek.blockSignals(True)
        self.window.seek.setValue(ms)
        self.window.seek.blockSignals(False)

    def frame_clock(self, index: int) -> str:
        """Format hh:mm:ss:ff, where ff counts frames inside the current second."""
        times = self.frame_times()
        if not times:
            return "00:00:00:00"
        whole = int(times[index] + 1e-7)
        first = self.frame_at(whole + 1e-7)
        if times[first] < whole - 1e-7:
            first += 1
        return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}:{index - first:02d}"

    def show_time(self):
        """Refresh the playback time when the layout changes, even while paused."""
        if self.window.full.active:
            elapsed = self.window.seek.value() / 1000
            duration = (self.window.meta or {}).get("duration") or 0
            self.window.clock.setText(f"{_elapsed(elapsed)} / {_elapsed(duration)}")
        else:
            self.window.clock.setText(self.frame_clock(self.frame))

    def show_clock(self):
        if self.window.meta is None and self.window.current is not None:
            return  # Keep the last reading while the next version opens instead of flashing F0/0.
        self.show_time()
        self.window.counter.setText(f"F{self.frame}/{(self.window.meta or {}).get('count', 0)}")
        if self.window.comparison.followers:
            self.window.view.counter = self.window.counter.text()
            self.window.view.update()
            self.window.comparison.sync()

    def playing(self) -> bool:
        """Whether playback runs, or will resume once the version being opened has loaded."""
        if self.opening is not None:
            return self.opening[1]
        return self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def scrub(self, ms: int):
        if self.opening is not None:
            self.opening = (ms, self.opening[1])
        self.settle(None)
        self.stepping = None
        self.window.view.show_still(None)
        self.feed.drop()
        self.media.setPosition(ms)

    def go_to_time(self, seconds: float):
        self.show_frame(self.frame_at(seconds))

    def step(self, delta: int):
        if not self.window.meta:
            return
        self.media.pause()
        times = self.frame_times()
        if times:
            self.at = times[max(0, min(len(times) - 1, self.frame + delta))]  # The user picked a new moment.
        self.show_frame(self.frame + delta)

    def jump_cut(self, direction: int):
        cuts = (self.window.meta or {}).get("cuts") or []
        if direction < 0:
            target = next((c for c in reversed(cuts) if c < self.frame), 0)
        else:
            target = next((c for c in cuts if c > self.frame), None)
        if target is None or (direction < 0 and target == self.frame):
            self.window.show_message("No more known cuts.")
            return
        self.step(target - self.frame)

    def show_frame(self, index: int):
        """Decode the exact frame by timestamp; playback resumes from it."""
        times = self.frame_times()
        if not times or self.window.current is None:
            return
        index = max(0, min(len(times) - 1, index))
        self._retire.stop()
        forward = index == self.frame + 1
        self.frame = self.stepping = index
        self.settle(int(times[index] * 1000))  # The rail goes straight to the stepped frame.
        if not self.window.seek.isSliderDown():
            self._place_rail(int(times[index] * 1000))
        self.show_clock()
        item = self.window.current

        def decode():
            clock, _ = self.window.session.load(item["id"], item["path"])
            if self._active_clock is not clock:
                if self._active_clock is not None:
                    self._active_clock.release()
                self._active_clock = clock
            pixels = clock.pixels(index, cancelled=lambda: self.stepping != index or self.window.current is not item)
            return None if pixels is None else (bgr_image(pixels), clock)

        def shown(result):
            if result is None:
                return
            image, clock = result
            # Play, a scrub or a newer step clears `stepping`; a late frame must not pull playback back.
            if self.window.current is item and self.stepping == index:
                self.stepping = None
                self.window.view.show_still(image)
                self.media.setPosition(int(times[index] * 1000))
                if forward:
                    self.window.run_job("ahead", lambda: clock.prefetch(index), lambda _: None)

        self.window.run_job("frame", decode, shown)

    def toggle_play(self):
        if self.window.current is None:
            return
        if self.opening is not None:
            self.opening = (self.opening[0], not self.opening[1])
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            return
        if self.window.view.still is not None or self.stepping is not None:
            self.media.setPosition(int(self.frame_times()[self.frame] * 1000))
            self.window.view.show_still(None)
        self.stepping = None
        self.media.play()

    def restart_play(self):
        if self.window.current is None:
            return
        self.stepping = None
        self.settle(None)
        self.window.view.show_still(None)
        self.media.setPosition(0)
        self.media.play()

    def toggle_mute(self):
        self.audio.setMuted(not self.audio.isMuted())
        self.window.mute.setStyleSheet(f"color: {AMBER if self.audio.isMuted() else TEXT};")
        self.window.mute.setText("muted" if self.audio.isMuted() else "mute")
        self.window.seek.show_muted(self.audio.isMuted())

    def set_range(self, edge: int):
        if not self.window.meta:
            return
        self.step(0)
        self.range[edge] = self.frame
        start, end = self.range
        if start is not None and end is not None and end < start:
            self.range = [end, start]
        start, end = self.range
        self.window.show_message(f"IN F{'-' if start is None else start}  OUT F{'-' if end is None else end}")
        self.window.draw_rail()

    def clear_range(self, keep_carry: bool = False):
        self.loops.stop()
        self.range = [None, None]
        self.looping = False
        self.window.loop.setText("loop")
        if not keep_carry:
            self.carry = None
        self.window.draw_rail()

    def toggle_loop(self):
        if not self.window.meta:
            return
        if self.looping:
            self.looping = False
            self.window.loop.setText("loop")
            self.loops.stop()
            return
        if None in self.range:
            self.window.show_message("Set a range with [ and ] first.")
            return
        self.looping = True
        self.window.loop.setText("looping")
        self.loops.start()
        self._restart_loop()

    def _restart_loop(self):
        self.stepping = None
        self.settle(None)
        self.window.view.show_still(None)
        self.media.setPosition(int(self.frame_times()[self.range[0]] * 1000))
        self.media.play()

    def _loop_tick(self):
        playing = self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self.looping and self.window.meta and None not in self.range and playing:
            if self.frame_at(self.media.position() / 1000) > self.range[1]:
                self._restart_loop()

    def _state(self, state):
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self._retire.start()
        self.window.play.setText("pause" if state == QMediaPlayer.PlaybackState.PlayingState else "play")
        if state != QMediaPlayer.PlaybackState.StoppedState:
            self.window.comparison.sync()

    def _status(self, status):
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        # setSource reports LoadedMedia for the old file first; only the load that follows LoadingMedia counts.
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.opening is not None and self.loading:
            ms, playing = self.opening
            self.opening, self.loading = None, False
            if self.stepping is None:
                self.media.setPosition(ms)
            if playing:
                self.media.play()
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.at = 0.0

    def _failed(self, error, text):
        self.window.view.hint = "Cannot play this file. " + (text or "Try an H.264 MP4 or another version.")
        self.window.view.frame = None
        self.window.view.update()
