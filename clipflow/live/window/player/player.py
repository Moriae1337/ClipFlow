"""Playback of the version on screen: exact frames, the seek position, and the looped In/Out range."""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QObject, QThreadPool, QTimer, QUrl
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink

from clipflow.live.window.player.playback import SystemAudioOutput, VideoFeed, frame_for
from clipflow.live.window.player.screen import bgr_image, picture_box

if TYPE_CHECKING:
    from clipflow.live.media import FrameIndex
    from clipflow.live.window.main import LiveWindow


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

    def __init__(self, window: "LiveWindow") -> None:
        super().__init__(window)
        self.window = window
        self._fixed_clock: tuple[float, list[float]] = (1.0, [])
        self._active_clock: Optional["FrameIndex"] = None
        self._retire = QTimer(self)
        self._retire.setSingleShot(True)
        self._retire.setInterval(1500)
        self._retire.timeout.connect(self._release_decoder)
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        # A seek to the current frame or a missing frame may never signal a new picture.
        self._scrub_timer.setInterval(250)
        self._scrub_timer.timeout.connect(self._flush_scrub)
        self._pending_seek: Optional[int] = None
        self._back_timer = QTimer(self)
        self._back_timer.setSingleShot(True)
        self._back_timer.setInterval(120)
        self._back_timer.timeout.connect(self._sync_back_step)
        self._back_ms: Optional[int] = None
        self.frame = 0
        self.at = 0.0
        self.settling: Optional[int] = None
        self.opening: Optional[tuple[int, bool]] = None
        self.loading = False
        self._fast_open = False
        self.stepping: Optional[int] = None
        self.jump_at: Optional[float] = None
        self.range: list[Optional[int]] = [None, None]
        self.looping = False
        self.carry: Optional[tuple[float, float, bool]] = None
        self.media = QMediaPlayer(self)
        self.audio = SystemAudioOutput(self)
        self.audio.setVolume(0.5)
        self.media.setAudioOutput(self.audio)
        self.media.setLoops(QMediaPlayer.Loops.Infinite)  # The whole video repeats until paused.
        self.sink = QVideoSink(self)
        self.media.setVideoSink(self.sink)
        self.video_pool = QThreadPool()
        self.video_pool.setMaxThreadCount(4)  # One conversion per picture at a time.
        self.loops = QTimer()
        self.loops.setInterval(15)

    def connect_view(self) -> None:
        """Follow the player's signals once the window has its picture and controls."""
        view = self.window.view
        self.feed = VideoFeed(self.sink, lambda: picture_box(view), self.video_pool)
        self.feed.ready.connect(self._show_video)
        self.window.speed.changed.connect(self.media.setPlaybackRate)
        self.window.seek.sliderReleased.connect(self._flush_scrub)
        self.media.positionChanged.connect(self.update_position)
        self.media.durationChanged.connect(self._duration)
        self.media.playbackStateChanged.connect(self._state)
        self.media.mediaStatusChanged.connect(self._status)
        self.media.errorOccurred.connect(self._failed)
        self.loops.timeout.connect(self._loop_tick)

    def _show_video(self, image: QImage) -> None:
        # The media backend can send frame zero before a paused seek reaches the requested frame.
        if self.stepping is None and (self.jump_at is None or self.playing()):
            self.window.view.show_video(image)
            if self._scrub_timer.isActive():
                self._flush_scrub()

    def retain_decoder(self, clock: "FrameIndex") -> None:
        """Retain only one native decoder across speculative and committed seeks on the decoder queue."""
        if self._active_clock is not clock:
            if self._active_clock is not None:
                self._active_clock.release()
            self._active_clock = clock

    def _release_decoder(self) -> None:
        """Return the stepping decoder's buffers after playback has resumed."""
        def release():
            if self._active_clock is not None:
                self._active_clock.release()
                self._active_clock = None

        # Serialize with exact seeks and prefetch on the same worker.
        self.window.run_job("retire", release, lambda _: None)

    def stop(self) -> None:
        """Stop playback and pending work of the shown version."""
        self._cancel_scrub()
        self._retire.stop()
        self.loops.stop()
        self.media.stop()
        self.video_pool.clear()

    def leave_version(self, at: Optional[float]) -> None:
        """Remember the moment the next version opens at: `at` seconds, or the one on screen."""
        self._cancel_scrub()
        self.at = self.selection_time(at)
        width, height = (self.window.meta or {}).get("size", (0, 0))
        self._fast_open = width * height >= 3840 * 2160
        self.jump_at = self.at if not self.playing() and (self.window.current or at is not None) else None

    def selection_time(self, at: Optional[float]) -> float:
        """Predict the next position without changing the current playback state."""
        if at is not None:
            return at
        # Until the previous version opens, keep the moment it was opened at.
        if self.opening is None and self.window.current and self.window.meta:
            # Paused or stepped, the moment is the shown frame's own time, so the next version lands on it exactly.
            times = self.frame_times()
            frame = max(0, min(len(times) - 1, self.frame))
            shown = times[frame] if times and not self.playing() else self.media.position() / 1000
            # A shorter version clamps the moment to its last frame. Unless the user moved since, keep the
            # moment they were at, so passing through a short version does not lose it.
            end = times[-1] if times else 0.0
            if not (self.at > end and abs(shown - end) < 0.1):
                return shown
        return self.at

    def open(self, path: Path, playing: bool) -> None:
        """Load `path` at the remembered moment and play it or stay paused there."""
        ms = int(self.at * 1000)
        self.settle(ms if self.at > 0 else None)
        self.window.seek.follow(ms)  # Show the new moment before the version has opened.
        # A seek or play() sent before the file has opened can be dropped, and playback then starts near 0;
        # _status repeats both once the media reports it is loaded.
        self.opening, self.loading = (ms, playing), False
        self.feed.drop()
        # Local 4K MP4s carry their stream tables in the container. Avoid lengthy packet probing.
        if hasattr(self.media, "playbackOptions"):
            options = self.media.playbackOptions()
            if self._fast_open and path.suffix.lower() == ".mp4":
                options.setProbeSize(32768)
                options.setPlaybackIntent(options.PlaybackIntent.LowLatencyStreaming)
            else:
                options.resetProbeSize()
                options.resetPlaybackIntent()
            self.media.setPlaybackOptions(options)
        self.media.setSource(QUrl.fromLocalFile(str(path)))
        self.media.setPosition(ms)
        # When jumping, the exact-frame decoder supplies the picture. Starting a second
        # paused decoder in Qt would duplicate the seek and block the next setSource.
        if not playing and self.jump_at is None:
            self.media.pause()

    def close(self) -> None:
        """Stop and release the media player."""
        self._cancel_scrub()
        self.stepping = self.opening = self.jump_at = None
        self.media.stop()
        self.media.setSource(QUrl())
        self.feed.drop()
        self._retire.stop()
        self._release_decoder()

    def restore_range(self) -> None:
        """Apply the range and loop carried over from the previous version."""
        if not self.carry:
            return
        first, last, looping = self.carry
        self.carry = None
        self.range = [self.frame_at(first), self.frame_at(last)]
        self.window.show_message(f"IN F{self.range[0]}  OUT F{self.range[1]}")
        if looping:
            self._set_looping(True)

    def _prepare_gpu(self) -> None:
        """Let Qt finish opening the initial video before waking a sleeping discrete adapter."""
        if self.opening is None and (self.window.meta or {}).get("gpu_candidate"):
            from clipflow.live.media import warm_cuda

            QTimer.singleShot(250, self, warm_cuda)

    def show_opened(self) -> None:
        """Show the exact frame a version was opened at, unless it plays."""
        self._prepare_gpu()
        if self.jump_at is not None and not self.playing():
            self.show_frame(self.frame_at(self.jump_at))
        self.jump_at = None  # Play pressed while the version opened: the paused jump no longer applies.
        self.update_position(self.media.position())

    def frame_times(self) -> list[float]:
        """Return the times of all frames in seconds."""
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
        """Return the frame shown at `seconds`."""
        return frame_for(self.frame_times(), seconds)

    def _duration(self, ms: int) -> None:
        self.window.seek.blockSignals(True)
        self.window.seek.setRange(0, max(0, ms))
        if self.settling is not None:
            self.window.seek.setValue(self.settling)  # A new range must not drag the handle to the start.
        self.window.seek.blockSignals(False)

    def settle(self, ms: Optional[int]) -> None:
        """Hold the rail and frame counter at `ms` until the newly opened version reaches it."""
        self.settling = ms
        if ms is not None:
            QTimer.singleShot(3000, lambda: self.settle(None) if self.settling == ms else None)

    def update_position(self, ms: int) -> None:
        """Follow the media position with the clock and the rail."""
        if self.window.seek.isSliderDown():
            return
        if self.settling is not None:
            if abs(ms - self.settling) > 80:
                return  # A freshly opened file reports 0 before it seeks; that is not a real position.
            self.settling = None
        if self.window.view.still is None and self.stepping is None:
            self.frame = self.frame_at(ms / 1000)
        if not self.playing() and self.window.meta:
            times = self.frame_times()
            if times:
                # Paused, the rail sits on the shown frame's time, not the decoder's nearby position.
                ms = int(times[max(0, min(len(times) - 1, self.frame))] * 1000)
        self.window.seek.follow(ms)
        self.show_clock()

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

    def show_time(self) -> None:
        """Refresh the playback time when the layout changes, even while paused."""
        if self.window.full.active:
            elapsed = self.window.seek.value() / 1000
            duration = (self.window.meta or {}).get("duration") or 0
            self.window.clock.setText(f"{_elapsed(elapsed)} / {_elapsed(duration)}")
        else:
            self.window.clock.setText(self.frame_clock(self.frame))

    def show_clock(self) -> None:
        """Show the time, frame and marked range."""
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

    def scrub(self, ms: int) -> None:
        """Allow one pending preview per decoded picture, with an immediate seek on release."""
        self.window.storage.touch()
        self._pending_seek = ms
        if not self.window.seek.isSliderDown() or not self._scrub_timer.isActive():
            self._flush_scrub()

    def _cancel_scrub(self) -> None:
        self._scrub_timer.stop()
        self._pending_seek = None
        self._back_timer.stop()
        self._back_ms = None

    def _sync_back_step(self) -> None:
        """Seek the playback backend once after a burst of exact reverse steps."""
        if self._back_ms is not None and not self.playing():
            self.media.setPosition(self._back_ms)

    def _flush_scrub(self) -> None:
        ms = self._pending_seek
        self._cancel_scrub()
        if ms is None:
            return
        if self.window.seek.isSliderDown():
            self._scrub_timer.start()
            self.frame = self.frame_at(ms / 1000)
            self.show_clock()
        self.jump_at = None
        if self.opening is not None:
            self.opening = (ms, self.opening[1])
        self.settle(None)
        self.stepping = None
        self.window.view.show_still(None)
        self.feed.drop()
        if self.media.playbackState() == QMediaPlayer.PlaybackState.StoppedState and not self.playing():
            self.media.pause()  # Scrubbing needs Qt pictures again after an exact paused jump.
        self.media.setPosition(ms)

    def go_to_time(self, seconds: float) -> None:
        """Show the frame at a time in seconds."""
        self.show_frame(self.frame_at(seconds))

    def step(self, delta: int) -> None:
        """Move by a number of frames and pause."""
        if not self.window.meta:
            return
        if self.playing():
            self.pause()
        times = self.frame_times()
        if times:
            self.at = times[max(0, min(len(times) - 1, self.frame + delta))]  # The user picked a new moment.
        self.show_frame(self.frame + delta)

    def show_frame(self, index: int) -> None:
        """Decode the exact frame by timestamp; playback resumes from it."""
        self.window.storage.touch()
        times = self.frame_times()
        if not times or self.window.current is None:
            return
        index = max(0, min(len(times) - 1, index))
        backward = self.jump_at is None and index == self.frame - 1
        repeated_back = backward and self._back_ms is not None
        self._cancel_scrub()
        self._retire.stop()
        forward = index == self.frame + 1
        self.frame = self.stepping = index
        ms = int(times[index] * 1000)
        if self.opening is not None:
            self.opening = (ms, self.opening[1])
        self.settle(ms)
        self.window.seek.follow(ms)
        self.show_clock()
        item = self.window.current

        def decode():
            clock = self.window.session.load(item["id"], item["path"])
            self.retain_decoder(clock)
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
                if backward:
                    self._back_ms = ms
                    self._back_timer.start()
                else:
                    self.media.setPosition(ms)
                if forward or (clock.gpu_candidate and not backward):
                    self.window.run_job("ahead", lambda: clock.prefetch(index), lambda _: None)
                elif repeated_back:
                    def prepare_previous():
                        clock.prefetch_back(index, cancelled=lambda: self._back_ms != ms)

                    self.window.run_job("ahead", prepare_previous, lambda _: None)

        self.window.run_job("frame", decode, shown)

    def pause(self) -> None:
        """Pause, also when the video is still loading and would start playing."""
        if self.opening is not None:
            self.opening = (self.opening[0], False)
        self.media.pause()

    def toggle_play(self) -> None:
        """Play or pause."""
        if self.window.current is None:
            return
        if self.opening is not None:
            self.opening = (self.opening[0], not self.opening[1])
            return
        if self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media.pause()
            return
        if self.window.view.still is not None or self.stepping is not None:
            self._cancel_scrub()
            self.media.setPosition(int(self.frame_times()[self.frame] * 1000))
            self.window.view.show_still(None)
        self.stepping = None
        self.media.play()

    def restart_play(self) -> None:
        """Play from the start of the version or range."""
        if self.window.current is not None:
            self._play_from(0)

    def _play_from(self, ms: int) -> None:
        self._cancel_scrub()
        self.stepping = None
        self.settle(None)
        self.window.view.show_still(None)
        self.media.setPosition(ms)
        self.media.play()

    def toggle_mute(self) -> None:
        """Switch the sound off or on."""
        self.audio.setMuted(not self.audio.isMuted())
        self.window.seek.show_muted(self.audio.isMuted())

    def set_range(self, edge: int) -> None:
        """Set In (0) or Out (1) at the current frame."""
        if not self.window.meta:
            return
        self.step(0)
        self.range[edge] = self.frame
        start, end = self.range
        if start is not None and end is not None and end < start:
            self.range[1 - edge] = None
            if self.looping:
                self._set_looping(False)
        start, end = self.range
        self.window.show_message(f"IN F{'-' if start is None else start}  OUT F{'-' if end is None else end}")
        self.window.draw_rail()

    def clear_range(self, keep_carry: bool = False) -> None:
        """Drop In and Out."""
        self.range = [None, None]
        self._set_looping(False)
        if not keep_carry:
            self.carry = None
        self.window.draw_rail()

    def toggle_loop(self) -> None:
        """Repeat the marked range, or stop doing so."""
        if not self.window.meta:
            return
        if self.looping:
            self._set_looping(False)
            return
        if None in self.range:
            self.window.show_message("Set a range with [ and ] first.")
            return
        self._set_looping(True)
        self._restart_loop()

    def _set_looping(self, on: bool) -> None:
        """Repeat the marked range, or the whole video when `on` is false."""
        self.looping = on
        self.window.loop.set_active(on)
        # A range that reaches the last frame must return to its own start, which `_status` does at the end.
        self.media.setLoops(QMediaPlayer.Loops.Once if on else QMediaPlayer.Loops.Infinite)
        if on:
            self.loops.start()
        else:
            self.loops.stop()

    def _restart_loop(self) -> None:
        assert self.range[0] is not None
        self._play_from(int(self.frame_times()[self.range[0]] * 1000))

    def _loop_ended(self) -> None:
        stopped = self.media.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia
        if stopped and self.looping and self.window.meta and None not in self.range:
            self._restart_loop()

    def _loop_tick(self) -> None:
        playing = self.media.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if self.looping and self.window.meta and self.range[1] is not None and playing:
            if self.frame_at(self.media.position() / 1000) > self.range[1]:
                self._restart_loop()

    def _state(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState:
            self._retire.start()
            self.window.change_panel.defer_comparison()
        self.window.play.set_active(state == QMediaPlayer.PlaybackState.PlayingState)
        if state != QMediaPlayer.PlaybackState.StoppedState:
            self.window.comparison.sync()

    def _status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.LoadingMedia:
            self.loading = True
        # setSource reports LoadedMedia for the old file first; only the load that follows LoadingMedia counts.
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.opening is not None and self.loading:
            ms, playing = self.opening
            self.opening, self.loading = None, False
            self._prepare_gpu()
            if playing:
                # Play can arrive after the exact picture, but before Qt finishes loading.
                self.jump_at = self.stepping = None
                self.window.view.show_still(None)
            if self.stepping is None:
                self.media.setPosition(ms)
            if playing:
                self.media.play()
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.at = 0.0
            if self.looping and self.window.meta and None not in self.range:
                QTimer.singleShot(0, self._loop_ended)  # The backend is still stopping while it reports this.

    def _failed(self, error: str, text: str) -> None:
        self.window.view.hint = "Cannot play this file. " + (text or "Try an H.264 MP4 or another version.")
        self.window.view.frame = None
        self.window.view.update()
