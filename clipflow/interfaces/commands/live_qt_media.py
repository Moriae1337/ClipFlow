"""One preview area for the library: still pictures, looping effect clips, videos and sounds."""

from typing import Optional

from PySide6.QtCore import QPointF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from clipflow.interfaces.commands.live_qt_panels import CARD, DIM, GREEN, SOFT, JumpSlider, button, label

AMBER = "#FFC172"


def _time(ms: int) -> str:
    seconds = max(0, ms) // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


class MediaPreview(QWidget):
    """Show an item and play it: a clip with and without its treatment, a video, or a sound with a playhead.

    The picture toggles the treatment in clip mode and plays or pauses otherwise.
    """

    def __init__(self):
        super().__init__()
        self.mode = "image"
        self.clip: Optional[dict] = None
        self.clip_frame = 0
        self.with_effect = True
        self.labels = ("effect on", "effect off")
        self.wave: Optional[QImage] = None
        self.ticks = QTimer(self)
        self.ticks.timeout.connect(self._tick)

        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setMinimumHeight(150)
        self.picture.setStyleSheet(f"background: {CARD}; color: #464D50;")
        self.picture.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.picture.mousePressEvent = self._clicked
        self.play = button("play", GREEN)
        self.play.clicked.connect(self.toggle_play)
        self.effect = button(self.labels[0], GREEN)
        self.effect.setToolTip("Switch between the plain clip and the treated one (or click the picture)")
        self.effect.clicked.connect(self.toggle_effect)
        self.seek = JumpSlider()
        self.seek.sliderMoved.connect(self._seek)
        self.seek.sliderPressed.connect(lambda: self._seek(self.seek.value()))
        self.clock = label("", DIM, 11)
        self.clock.setMinimumWidth(80)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 4, 0, 0)
        controls.addWidget(self.play)
        controls.addWidget(self.effect)
        controls.addWidget(self.seek, 1)
        controls.addWidget(self.clock)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.picture)
        layout.addLayout(controls)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._video_frame)
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(lambda ms: self.seek.setRange(0, max(0, ms)))
        self.player.playbackStateChanged.connect(lambda _: self._buttons())
        self.player.errorOccurred.connect(lambda _, text: self.clock.setText(text[:60] or "Cannot play"))
        self.show_image(None, "")

    # Modes --------------------------------------------------------------------------------

    def stop(self):
        """Stop sound, video and clip playback; the picture stays."""
        self.ticks.stop()
        self.player.stop()
        self.player.setSource(QUrl())
        self.clip = None

    def show_image(self, image: Optional[QImage], text: str = ""):
        self.stop()
        self.mode = "image"
        if image is None or image.isNull():
            self.picture.clear()
            self.picture.setText(text)
        else:
            self._fit(image)
        self._buttons()

    def start_clip(self, result: dict, labels: tuple[str, str] = ("effect on", "effect off")):
        """Loop plain and treated frames of the preview clip, starting with the treatment on."""
        self.stop()
        self.mode, self.clip, self.clip_frame, self.labels = "clip", result, 0, labels
        self.with_effect = True
        self.seek.setRange(0, len(result["plain"]) - 1)
        self.ticks.start(max(15, round(1000 / (result.get("fps") or 24))))
        self._paint_clip()
        self._buttons()

    def play_media(self, kind: str, path: str, picture: Optional[QImage] = None, start: bool = False):
        """Prepare a video or a sound; ``picture`` is the still or waveform shown until it plays."""
        self.stop()
        self.mode = kind
        self.wave = picture if kind == "audio" else None
        if picture is not None and not picture.isNull():
            self._fit(picture)
        self.player.setSource(QUrl.fromLocalFile(path))
        self.seek.setRange(0, 0)
        self.clock.setText("")
        if start:
            self.player.play()
        self._buttons()

    # Controls -----------------------------------------------------------------------------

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
                self.player.play()
        self._buttons()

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
            self.player.setPosition(int(min(1, max(0, share)) * self.player.duration()))
            if not self.playing():
                self.player.play()
        elif self.mode in ("audio", "video"):
            self.toggle_play()

    def _seek(self, value: int):
        if self.mode == "clip" and self.clip:
            self.clip_frame = value
            self._paint_clip()
        elif self.mode in ("audio", "video"):
            self.player.setPosition(value)

    def _buttons(self):
        playable = self.mode != "image"
        self.play.setVisible(playable)
        self.seek.setVisible(playable)
        self.clock.setVisible(playable)
        self.effect.setVisible(self.mode == "clip")
        self.play.setText("pause" if self.playing() else "play")
        if self.mode == "clip":
            self.effect.setText(self.labels[0] if self.with_effect else self.labels[1])
            self.effect.setStyleSheet(f"color: {GREEN if self.with_effect else SOFT};")

    # Painting -----------------------------------------------------------------------------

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
                self._fit(image)

    def _position(self, ms: int):
        if self.mode not in ("audio", "video"):
            return
        if not self.seek.isSliderDown():
            self.seek.blockSignals(True)
            self.seek.setValue(ms)
            self.seek.blockSignals(False)
        self.clock.setText(f"{_time(ms)} / {_time(self.player.duration())}")
        if self.mode == "audio" and self.wave is not None and self.player.duration() > 0:
            image = self.wave.copy()
            painter = QPainter(image)
            x = image.width() * ms / self.player.duration()
            painter.fillRect(0, 0, int(x), image.height(), QColor(255, 255, 255, 28))  # Played part.
            painter.setPen(QPen(QColor(AMBER), 2))
            painter.drawLine(QPointF(x, 0), QPointF(x, image.height()))
            painter.end()
            self._fit(image)
