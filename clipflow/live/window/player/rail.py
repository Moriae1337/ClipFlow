"""The seek rail: loudness, notes, the marked range and changes."""

from typing import Optional, Sequence

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPixmap, QPolygonF

from clipflow.live.media import STEP
from clipflow.live.window.ui.style import BLUE, CHANGE, STATUS_COLORS
from clipflow.live.window.ui.widgets import JumpSlider

AHEAD = "#56636A"  # Loudness that has not played yet.


class Rail(JumpSlider):
    """The seek bar over the version's loudness, with note diamonds and In/Out."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(40)
        self.compact = False
        self.duration = 0.0
        self.levels: Sequence[float] = ()  # Loudness from 0 to 1, one per `media.STEP` seconds.
        self.drawn: tuple = ()
        self.waves: dict[str, QPixmap] = {}
        self.muted = False
        self.notes: list[tuple[float, str]] = []  # (seconds, status)
        self.range: tuple[Optional[float], Optional[float]] = (None, None)
        self.changes: list[tuple[float, float]] = []  # Start and end seconds, shown with D.

    def show_levels(self, levels: Sequence[float]) -> None:
        """Draw the loudness of the version."""
        # One loud hit must not flatten the rest, so the loudest hundredth of the time is cut off.
        top = sorted(levels)[int(len(levels) * 0.99)] if len(levels) else 0
        self.levels, self.drawn = [min(1.0, float(level / top)) for level in levels] if top else (), ()
        self._update_tip()
        self.update()

    def set_compact(self, compact: bool) -> None:
        """Keep the slider's click and drag area taller than the full-screen track."""
        self.compact = compact
        self.setMinimumHeight(20 if compact else 40)
        self.setStyleSheet("""
            QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #56636A; }
            QSlider::sub-page:horizontal { background: palette(accent); border-radius: 2px; }
            QSlider::handle:horizontal { width: 10px; margin: -3px 0; border-radius: 5px; background: white; }
        """ if compact else "")
        self._update_tip()
        self.update()

    def _update_tip(self) -> None:
        self.setToolTip("Sound: the taller, the louder." if self.levels and not self.compact else "")

    def show_muted(self, muted: bool) -> None:
        """Dim the loudness while the sound is off."""
        self.muted = muted
        self.update()

    def _x(self, seconds: float) -> float:
        return 3 + (self.width() - 6) * seconds / self.duration

    def _wave(self, color: str) -> QPixmap:
        """Cache the loudness until the waveform or the rail changes."""
        size = self.size() * self.devicePixelRatio()
        key = (size.width(), size.height(), self.duration, self.palette().link().color().rgb())
        if key != self.drawn:
            self.drawn, self.waves = key, {}
        if color not in self.waves:
            picture = QPixmap(size)
            picture.setDevicePixelRatio(self.devicePixelRatio())
            picture.fill(Qt.GlobalColor.transparent)
            painter = QPainter(picture)
            middle, room = self.height() / 2, self.height() / 2 - 6
            step = self.duration / max(1, self.width() - 6) / STEP
            for column in range(self.width() - 6):
                first = int(column * step)
                if first >= len(self.levels):
                    break
                level = float(max(self.levels[first:max(first + 1, int((column + 1) * step))]))
                tall = round(level ** 1.5 * room)  # The curve keeps beats apart from the steady part of a song.
                painter.fillRect(column + 3, int(middle) - tall, 1, 2 * tall, QColor(color))
            painter.end()
            self.waves[color] = picture
        return self.waves[color]

    def _paint_sound(self, painter: QPainter) -> None:
        """Show the loudness behind the groove, highlighting the played part, all gray while muted."""
        played = int(self._x(self.value() / 1000))
        painter.drawPixmap(0, 0, self._wave(AHEAD))
        if self.muted:
            return
        painter.setClipRect(0, 0, played, self.height())
        painter.drawPixmap(0, 0, self._wave(self.palette().link().color().darker(128).name()))

    def paintEvent(self, event: QPaintEvent) -> None:
        if self.duration > 0 and not self.compact:
            painter = QPainter(self)
            self._paint_sound(painter)
            painter.end()
        super().paintEvent(event)
        if self.duration <= 0 or self.compact:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = self.height() / 2
        for first, last in self.changes:
            x = self._x(first)
            painter.fillRect(int(x), int(middle + 3), max(3, int(self._x(last) - x)), 4, QColor(CHANGE))
        start, end = self.range
        if start is not None and end is not None:
            painter.fillRect(int(self._x(start)), int(middle - 1), max(2, int(self._x(end) - self._x(start))), 3,
                             QColor(BLUE))
        for at in (start, end):
            if at is not None:
                painter.fillRect(int(self._x(at)), int(middle - 8), 2, 16, QColor(BLUE))
        for seconds, status in self.notes:
            x = self._x(seconds)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(STATUS_COLORS.get(status, "#F0D06D")))
            painter.drawPolygon(QPolygonF([QPointF(x, middle - 9), QPointF(x + 4, middle - 5),
                                           QPointF(x, middle - 1), QPointF(x - 4, middle - 5)]))
        painter.end()
