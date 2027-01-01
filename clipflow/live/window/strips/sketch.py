"""Draw on the shown frame while writing a note, and show a saved note's drawing on its frame."""

from typing import TYPE_CHECKING, Any, Optional, cast

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import QWidget

from clipflow.live.review.sketch import MAX_MARKS, MAX_POINTS, PINK, inks, outline

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

STEP = 0.003  # Pen points closer than this share of the picture are skipped.
SHORTEST = 0.01  # A shorter stroke is a stray click.


def _length(points: list) -> float:
    return max(max(abs(x - points[0][0]), abs(y - points[0][1])) for x, y in points)


class Palette(QWidget):
    """A small popup with every colour: shades of one hue in the square, the hues in the strip under it."""

    picked = Signal(str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFixedSize(196, 160)
        self.square, self.strip = QRectF(8, 8, 180, 118), QRectF(8, 136, 180, 14)
        self.hue, self.strength, self.light = 0.0, 1.0, 1.0
        self.part: Optional[QRectF] = None

    def open_over(self, button: QWidget, color: str) -> None:
        """Show the popup above `button` with `color` marked."""
        shade: Any = QColor(color).getHsvF()
        hue, self.strength, self.light, _ = shade
        self.hue = hue if hue >= 0 else self.hue  # White, grey and black have no hue of their own.
        corner = button.mapToGlobal(QPoint(0, -self.height() - 4))
        screen = button.screen().availableGeometry()
        self.move(max(screen.left(), min(corner.x(), screen.right() - self.width())), max(screen.top(), corner.y()))
        self.show()

    def _take(self, at: QPointF) -> None:
        assert self.part is not None  # Set by the press that started this drag.
        x = max(0.0, min(1.0, (at.x() - self.part.x()) / self.part.width()))
        if self.part is self.strip:
            self.hue = min(x, 0.999)
            if self.strength < 0.05 or self.light < 0.05:
                self.strength = self.light = 1.0  # From white or black, a hue alone would change nothing.
        else:
            self.strength = x
            self.light = 1 - max(0.0, min(1.0, (at.y() - self.part.y()) / self.part.height()))
        self.update()
        self.picked.emit(QColor.fromHsvF(self.hue, self.strength, self.light).name().upper())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self.rect().contains(event.position().toPoint()):
            super().mousePressEvent(event)  # A click outside closes the popup.
            return
        self.part = self.square if event.position().y() < self.strip.top() - 5 else self.strip
        self._take(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.part is not None:
            self._take(event.position())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.part = None

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#15191B"))
        painter.setPen(QColor("#3A4144"))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        for clear, full, end in (("#FFFFFF", QColor.fromHsvF(self.hue, 1, 1), self.square.topRight()),
                                 (QColor(0, 0, 0, 0), "#000000", self.square.bottomLeft())):
            shade = QLinearGradient(self.square.topLeft(), end)
            shade.setColorAt(0, QColor(clear))
            shade.setColorAt(1, QColor(full))
            painter.fillRect(self.square, shade)
        hues = QLinearGradient(self.strip.topLeft(), self.strip.topRight())
        for step in range(7):
            hues.setColorAt(step / 6, QColor.fromHsvF(min(step / 6, 0.999), 1, 1))
        painter.fillRect(self.strip, hues)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        spots = (QPointF(self.square.x() + self.strength * self.square.width(),
                         self.square.y() + (1 - self.light) * self.square.height()),
                 QPointF(self.strip.x() + self.hue * self.strip.width(), self.strip.center().y()))
        for color, width in (("#111111", 4), ("#FFFFFF", 2)):
            painter.setPen(QPen(QColor(color), width))
            for spot in spots:
                painter.drawEllipse(spot, 5, 5)


class SketchPad(QObject):
    """Turn mouse strokes over the player's main picture into the drawing of the note being written."""

    def __init__(self, window: "LiveWindow") -> None:
        super().__init__(window)
        self.window, self.view, self.panel = window, window.view, window.note_panel
        self.active = False
        self.tool: Optional[str] = None
        self.color = PINK  # Kept for the next note.
        self.typed = False  # Whether the comment changed after the last stroke.
        self.palette = Palette(window)
        self.palette.picked.connect(self.paint_with)
        self.marks: list[dict] = []
        self.frame = 0
        self.stroke: Optional[dict] = None
        self.view.sketch = self
        self.view.installEventFilter(self)
        self.panel.comment.installEventFilter(self)
        self.panel.changed.connect(self._panel_changed)
        self.panel.tool_picked.connect(self.use)
        self.panel.color.clicked.connect(lambda: self.palette.open_over(self.panel.color, self.color))
        self.panel.undo.clicked.connect(self.undo)
        self.panel.comment.textEdited.connect(self._typing)
        # The comment box takes Ctrl+Z only on a Latin layout; a shortcut finds the key on any other one.
        self.shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Undo), window)
        self.shortcut.setEnabled(False)
        self.shortcut.activated.connect(self.step_back)

    def _panel_changed(self) -> None:
        if self.panel.writing != self.active:
            self.active, self.marks, self.stroke = self.panel.writing, [], None
            self.typed = False
            self.shortcut.setEnabled(self.active)
            self.use("pen" if self.active else None)
        self.view.update()

    def use(self, tool: Optional[str]) -> None:
        """Draw with `tool`; with None the mouse moves the zoomed picture again."""
        self.tool = tool or None
        self._show_tools()
        self._cursor()

    def paint_with(self, color: str) -> None:
        """Draw the next strokes in `color`, picking up the pen when no tool is in use."""
        self.color = color
        self.use(self.tool or "pen")

    def _show_tools(self) -> None:
        self.panel.show_tools(self.tool, self.color, bool(self.marks))

    def _cursor(self) -> None:
        if self.tool:
            self.view.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.view.setCursor(Qt.CursorShape.OpenHandCursor if self.view.zoom > 1 else Qt.CursorShape.ArrowCursor)

    def _typing(self) -> None:
        self.typed = True

    def step_back(self) -> None:
        """Take back the latest action: typing done after the last stroke, or that stroke."""
        comment = self.panel.comment
        if comment.isUndoAvailable() and (self.typed or not self.marks):
            comment.undo()
        else:
            self.undo()

    def undo(self) -> None:
        """Take back the last stroke."""
        self.marks = self.marks[:-1]
        self._show_tools()
        self.view.update()

    def result(self) -> Optional[dict]:
        """The drawing to save with the note, or None."""
        return dict(frame=self.frame, marks=self.marks) if self.marks else None

    def _shown(self) -> Optional[int]:
        """The exact frame on screen; None while playing or while another frame is being decoded."""
        window = self.window
        return window.player.frame if self.view.still is not None and window.player.stepping is None else None

    def _ready(self) -> bool:
        """Whether a stroke can start; otherwise stop on the frame that takes it."""
        shown = self._shown()
        if self.marks and shown != self.frame:
            self.window.player.step(self.frame - self.window.player.frame)
            self.window.show_message(f"This drawing is on F{self.frame}. Undo it to draw on another frame.")
            return False
        if shown is None:
            self.window.player.step(0)
            return False
        if len(self.marks) >= MAX_MARKS:
            self.window.show_message(f"A drawing holds up to {MAX_MARKS} strokes.")
            return False
        self.frame = shown
        return True

    def _point(self, at: QPointF) -> list[float]:
        shown = self.view.target(cast(QImage, self.view.shown_image()))
        return [max(0.0, min(1.0, (at.x() - shown.x()) / shown.width())),
                max(0.0, min(1.0, (at.y() - shown.y()) / shown.height()))]

    def eventFilter(self, watched: QObject, event: Any) -> bool:
        kind = event.type()
        if watched is self.panel.comment:
            if kind == QEvent.Type.KeyPress and event.matches(QKeySequence.StandardKey.Undo):
                self.step_back()
                return True
            return False
        if not self.active or not self.tool:
            return False
        if kind == QEvent.Type.MouseButtonDblClick:
            return True  # Two quick strokes must not reset the zoom.
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self.panel.comment.setFocus()  # The click just gave the keyboard to the window.
            image = self.view.shown_image()
            if image is not None and self.view.target(image).contains(event.position()) and self._ready():
                self.stroke = dict(tool=self.tool, color=self.color, points=[self._point(event.position())])
            return True
        if kind == QEvent.Type.MouseMove:
            self._cursor()
            if self.stroke is not None:
                self._extend(self._point(event.position()))
            return True
        if kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            if self.stroke is not None:
                self._extend(self._point(event.position()))
                if _length(self.stroke["points"]) >= SHORTEST:
                    self.marks = [*self.marks, self.stroke]
                    self.typed = False
                self.stroke = None
                self._show_tools()
                self.view.update()
            return True
        return False

    def _extend(self, point: list[float]) -> None:
        assert self.stroke is not None
        points = self.stroke["points"]
        if self.stroke["tool"] == "arrow":
            self.stroke["points"] = [points[0], point]
        elif len(points) < MAX_POINTS and _length([points[-1], point]) >= STEP:
            points.append(point)
        self.view.update()

    def _saved(self) -> tuple[Optional[int], list]:
        """The open note's drawing and its frame in the shown version."""
        note = None if self.panel.isHidden() else self.panel.note()
        if not note or not note.get("sketch"):
            return None, []
        if self.panel.note_frame(note) is None:  # Written on another version.
            return None, []
        return note["sketch"]["frame"], note["sketch"]["marks"]

    def paint(self, painter: QPainter, target: QRectF) -> None:
        """Paint the drawing that belongs to the shown frame over the picture at `target`."""
        shown = self._shown()
        if self.active:
            frame: Optional[int] = self.frame
            marks = self.marks + ([self.stroke] if self.stroke else [])
        else:
            frame, marks = self._saved()
        if shown is None or shown != frame or not marks:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.translate(target.topLeft())
        for mark in marks:
            lines = [QPolygonF([QPointF(x, y) for x, y in line])
                     for line in outline(mark, target.width(), target.height())]
            for color, width in zip(inks(mark), (5.5, 3)):
                painter.setPen(QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                    Qt.PenJoinStyle.RoundJoin))
                for line in lines:
                    painter.drawPolyline(line)
        painter.restore()
