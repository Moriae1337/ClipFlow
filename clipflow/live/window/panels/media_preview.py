"""One preview area for the library: still pictures, looping effect clips, videos and sounds."""

from typing import Optional

from PySide6.QtCore import QPointF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from clipflow.live.window.widgets import BLUE, CARD, DIM, GREEN, SOFT, JumpSlider, button, label

AMBER = "#FFC172"


def _time(ms: int) -> str:
    seconds = max(0, ms) // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


class SystemAudioOutput(QAudioOutput):
    """Play on the system's default device and follow it when headphones connect or disconnect."""

    def __init__(self, parent=None):
        super().__init__(parent)
        # Qt picks the default device once, so without this sound stays on a disconnected one.
        self.devices = QMediaDevices(self)
        self.devices.audioOutputsChanged.connect(self.follow)

    def follow(self):
        self.setDevice(QMediaDevices.defaultAudioOutput())


class MarkedSlider(JumpSlider):
    """A position bar that shows the marked part, like the seek bar of the player."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(22)
        self.marks: list[Optional[int]] = [None, None]

    def paintEvent(self, event):
        super().paintEvent(event)
        length = self.maximum() - self.minimum()
        if length <= 0:
            return
        painter = QPainter(self)
        middle = self.height() // 2
        ends = [None if at is None else 3 + int((self.width() - 6) * (at - self.minimum()) / length) for at in self.marks]
        if None not in ends:
            painter.fillRect(ends[0], middle - 1, max(2, ends[1] - ends[0]), 3, QColor(BLUE))
        for x in ends:
            if x is not None:
                painter.fillRect(x, middle - 8, 2, 16, QColor(BLUE))
        painter.end()


class MediaPreview(QWidget):
    """Show an item and play it: a clip with and without its treatment, a video, or a sound with a playhead.

    The picture toggles the treatment in clip mode and plays or pauses otherwise.
    """

    def __init__(self):
        super().__init__()
        self.mode = "image"
        self.clip: Optional[dict] = None
        self.span: Optional[tuple[int, int]] = None  # The part of a video to play, in milliseconds.
        self.markable = False  # Whether a part of this sound or video can be marked.
        self.marks: list[Optional[int]] = [None, None]  # In and Out, in milliseconds of the file.
        self.last = 0  # The previous position, to notice playback crossing Out.
        self.clip_frame = 0
        self.with_effect = True
        self.labels = ("effect on", "effect off")
        self.wave: Optional[QImage] = None
        self.loading = QTimer(self)
        self.loading.setSingleShot(True)
        self.loading.timeout.connect(self._placeholder)
        self.ticks = QTimer(self)
        self.ticks.timeout.connect(self._tick)

        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setMinimumHeight(150)
        self.picture.setStyleSheet(f"background: {CARD}; color: #464D50;")
        self.picture.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.picture.mousePressEvent = self._clicked
        self.picture.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # Keys leave the search box.
        self.play = button("play", GREEN)
        self.play.setMinimumWidth(56)  # Room for "pause" too.
        self.play.clicked.connect(self.toggle_play)
        self.effect = button(self.labels[0], GREEN)
        self.effect.setToolTip("Switch between the plain clip and the treated one (or click the picture)")
        self.effect.clicked.connect(self.toggle_effect)
        self.seek = MarkedSlider()
        self.seek.sliderMoved.connect(self._seek)
        self.seek.sliderPressed.connect(lambda: self._seek(self.seek.value()))
        self.clock = label("", DIM, 11)
        self.clock.setMinimumWidth(80)
        self.edges = (button("[", BLUE), button("]", BLUE))
        for edge, (control, name) in enumerate(zip(self.edges, ("Start", "End"))):
            control.setToolTip(f"{name} of the part to attach ({'[]'[edge]})")
            control.clicked.connect(lambda _=False, chosen=edge: self.mark(chosen))
        self.unmark = button("", BLUE)
        self.unmark.setToolTip("Click to use the whole item again")
        self.unmark.clicked.connect(self.clear_marks)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 4, 0, 0)
        controls.addWidget(self.play)
        controls.addWidget(self.effect)
        controls.addWidget(self.seek, 1)
        controls.addWidget(self.clock)
        for control in self.edges:
            controls.addWidget(control)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.picture)
        layout.addLayout(controls)
        layout.addWidget(self.unmark, alignment=Qt.AlignmentFlag.AlignLeft)

        self.player = QMediaPlayer(self)
        self.audio = SystemAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._video_frame)
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(lambda ms: self.seek.setRange(*self.span or (0, max(0, ms))))
        self.player.mediaStatusChanged.connect(self._ready)
        self.player.playbackStateChanged.connect(lambda _: self._buttons())
        self.player.errorOccurred.connect(lambda _, text: self.clock.setText(text[:60] or "Cannot play"))
        self.show_image(None, "")

    # Modes

    def stop(self):
        """Stop sound, video and clip playback; the picture stays."""
        self.loading.stop()
        self.mode = "image"
        self.ticks.stop()
        self.player.stop()
        self.player.setSource(QUrl())
        self.clip = None
        self.span = None
        self.markable, self.last = False, 0
        self.clear_marks()

    def _placeholder(self):
        text = "Play video" if self.mode == "video" else "Preparing preview..."
        self.picture.setText(text)

    def begin_loading(self):
        """Stop playback without flashing a placeholder between fast selections."""
        self.setEnabled(False)
        self.stop()
        self.loading.start(160)

    def pending_motion(self, image: QImage):
        """Keep the control row in place while the new animation renders."""
        self.begin_loading()
        if not image.isNull():
            self.loading.stop()
            self._fit(image)

    def set_waveform(self, image: QImage):
        """Add a waveform without resetting playback or marks."""
        if self.mode == "audio" and not image.isNull():
            self.loading.stop()
            self.wave = image
            if self.player.duration() > 0:
                self._paint_wave(self.player.position())
            else:
                self._fit(image)

    def video_poster(self, image: QImage):
        """Fill a pending poster only until the first decoded video frame."""
        if self.mode == "video" and self.waiting_for_frame and not image.isNull():
            self.loading.stop()
            self._fit(image)

    def show_image(self, image: Optional[QImage], text: str = ""):
        self.stop()
        self.setEnabled(True)
        if image is None or image.isNull():
            self.picture.clear()
            self.picture.setText(text)
        else:
            self._fit(image)
        self._buttons()

    def start_clip(self, result: dict, labels: tuple[str, str] = ("effect on", "effect off")):
        """Loop plain and treated frames of the preview clip, starting with the treatment on."""
        self.stop()
        self.setEnabled(True)
        self.mode, self.clip, self.clip_frame, self.labels = "clip", result, 0, labels
        self.with_effect = True
        self.seek.setRange(0, len(result["plain"]) - 1)
        self.ticks.start(max(15, round(1000 / (result.get("fps") or 24))))
        self._paint_clip()
        self._buttons()

    def play_media(self, kind: str, path: str, picture: Optional[QImage] = None,
                   span: Optional[tuple[float, float]] = None, markable: bool = False):
        """Prepare a video or a sound; `picture` is the still or waveform shown until it plays.

        Args:
            span: Start and end in seconds of the only part to play.
            markable: Let the user mark a shorter part with [ and ].
        """
        self.stop()
        self.setEnabled(True)
        self.waiting_for_frame = kind == "video"
        self.markable = markable
        self.span = (round(span[0] * 1000), round(span[1] * 1000)) if span else None
        self.mode = kind
        self.wave = picture if kind == "audio" else None
        if picture is not None and not picture.isNull():
            self._fit(picture)
        else:
            self.wave = None
            self.loading.start(160)
        self.player.setSource(QUrl.fromLocalFile(path))
        self.seek.setRange(0, 0)
        self.clock.setText("")
        self._buttons()

    # Controls

    def toggle_play(self):
        if self.mode == "clip":
            if self.ticks.isActive():
                self.ticks.stop()
            else:
                self.ticks.start()
        elif self.mode in ("audio", "video"):
            if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()
            else:
                if self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:
                    self.player.setPosition(0)
                start, end = self.marks
                if end is not None and abs(self.player.position() - end) < 60:  # Hear the marked part again.
                    self._jump(start or (self.span or (0,))[0])
                self.player.play()
        self._buttons()

    def mark(self, edge: int) -> bool:
        """Set In (0) or Out (1) at the current position; `False` when this item has no part to mark."""
        if not self.markable or self.mode not in ("audio", "video") or self.player.duration() <= 0:
            return False
        first, last = self.span or (0, self.player.duration())
        self.marks[edge] = min(last, max(first, self.player.position()))
        start, end = self.marks
        if start is not None and end is not None and start >= end:
            # Marked the other way round; two marks at one point leave only the new one.
            self.marks = [end, start] if start > end else [start if edge == 0 else None, end if edge == 1 else None]
        self.last = self.player.position()
        self._show_marks()
        return True

    def clear_marks(self):
        self.marks = [None, None]
        self._show_marks()

    def part(self) -> Optional[tuple[float, float]]:
        """Return the marked part in seconds of the file, with an unset edge at the end of the item."""
        if self.marks == [None, None]:
            return None
        first, last = self.span or (0, self.player.duration())
        start, end = self.marks
        return (first if start is None else start) / 1000, (last if end is None else end) / 1000

    def _show_marks(self):
        self.seek.marks = list(self.marks)
        self.seek.update()
        part = self.part()
        self.unmark.setText(f"{part[0]:.2f} - {part[1]:.2f}s  \u00d7" if part else "")
        self.unmark.setVisible(part is not None)
        if self.mode == "audio" and self.wave is not None and self.player.duration() > 0:
            self._paint_wave(self.player.position())

    def toggle_effect(self):
        if self.mode == "clip":
            self.with_effect = not self.with_effect
            self._paint_clip()
            self._buttons()

    def playing(self) -> bool:
        if self.mode == "clip":
            return self.ticks.isActive()
        return self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _clicked(self, event):
        if self.mode == "clip":
            self.toggle_effect()
        elif self.mode == "audio" and self.wave is not None and self.player.duration() > 0:
            # Clicking the waveform jumps there, like a sound editor.
            shown = self.picture.pixmap()
            left = (self.picture.width() - shown.width()) / 2 if shown else 0
            share = (event.position().x() - left) / max(1, shown.width() if shown else self.picture.width())
            self._jump(int(min(1, max(0, share)) * self.player.duration()))
            if not self.playing():
                self.player.play()
        elif self.mode in ("audio", "video"):
            self.toggle_play()

    def _seek(self, value: int):
        if self.mode == "clip" and self.clip:
            self.clip_frame = value
            self._paint_clip()
        elif self.mode in ("audio", "video"):
            self._jump(value)

    def _jump(self, ms: int):
        self.last = ms  # A jump over Out is not playback reaching it.
        self.player.setPosition(ms)

    def _buttons(self):
        if not self.isEnabled():
            return
        playable = self.mode != "image"
        self.play.setVisible(playable)
        self.seek.setVisible(playable)
        self.clock.setVisible(playable)
        self.effect.setVisible(self.mode == "clip")
        for control in self.edges:
            control.setVisible(self.markable and playable)
        self.play.setText("pause" if self.playing() else "play")
        if self.mode == "clip":
            self.effect.setText(self.labels[0] if self.with_effect else self.labels[1])
            self.effect.setStyleSheet(f"color: {GREEN if self.with_effect else SOFT};")

    # Painting

    def _fit(self, image: QImage):
        size = QSize(max(200, self.picture.width() - 12), 300)
        self.picture.setPixmap(QPixmap.fromImage(image.scaled(
            size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))

    def _tick(self):
        if self.clip:
            self.clip_frame = (self.clip_frame + 1) % len(self.clip["plain"])
            self._paint_clip()

    def _paint_clip(self):
        pixels = self.clip["treated" if self.with_effect else "plain"][self.clip_frame]
        height, width = pixels.shape[:2]
        self._fit(QImage(pixels.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888))
        if not self.seek.isSliderDown():
            self.seek.blockSignals(True)
            self.seek.setValue(self.clip_frame)
            self.seek.blockSignals(False)
        fps = self.clip.get("fps") or 24
        self.clock.setText(f"{self.clip_frame / fps:4.2f}s")

    def _video_frame(self, frame):
        if self.mode == "video":
            image = frame.toImage()
            if not image.isNull():
                self.waiting_for_frame = False
                self.loading.stop()
                self._fit(image)

    def _ready(self, status):
        if self.span and status == QMediaPlayer.MediaStatus.LoadedMedia:
            self.player.setPosition(self.span[0])

    def _position(self, ms: int):
        if self.mode not in ("audio", "video"):
            return
        if self.span and ms >= self.span[1]:
            self.player.pause()
            self._jump(self.span[0] if self.marks[0] is None else self.marks[0])
            return
        start, end = self.marks
        crossed = end is not None and self.last < end <= ms and self.playing()
        self.last = ms
        if crossed:
            self.player.pause()
            self._jump(start if start is not None else (self.span or (0,))[0])
            return
        if not self.seek.isSliderDown():
            self.seek.blockSignals(True)
            self.seek.setValue(ms)
            self.seek.blockSignals(False)
        self.clock.setText(f"{_time(ms)} / {_time(self.player.duration())}")
        if self.mode == "audio" and self.wave is not None and self.player.duration() > 0:
            self._paint_wave(ms)

    def _paint_wave(self, ms: int):
        """Draw the waveform with its played part, the marked part and the playhead."""
        assert self.wave is not None
        image = self.wave.copy()
        painter = QPainter(image)
        x = image.width() * ms / self.player.duration()
        painter.fillRect(0, 0, int(x), image.height(), QColor(255, 255, 255, 28))  # Played part.
        scale = image.width() / self.player.duration()
        if part := self.part():
            shade = QColor(BLUE)
            shade.setAlpha(60)
            left, right = (int(at * 1000 * scale) for at in part)
            painter.fillRect(left, 0, max(1, right - left), image.height(), shade)
        painter.setPen(QPen(QColor(BLUE), 2))
        for at in self.marks:
            if at is not None:
                painter.drawLine(QPointF(at * scale, 0), QPointF(at * scale, image.height()))
        painter.setPen(QPen(QColor(AMBER), 2))
        painter.drawLine(QPointF(x, 0), QPointF(x, image.height()))
        painter.end()
        self._fit(image)
