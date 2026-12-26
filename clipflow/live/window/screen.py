"""The video screen of ClipFlow Live and the small widgets and jobs around it."""

import json
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QRunnable,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from clipflow.live.player_service import ReviewSession
from clipflow.live.window.widgets import AMBER, DIM, GREEN, MENU, TEXT


class Done(QObject):
    finished = Signal(int, object)


class Job(QRunnable):
    """Run one blocking call off the UI thread; stale jobs skip their work."""

    def __init__(self, seq: int, current: Callable[[], int], work: Callable[[], object], done: Done):
        super().__init__()
        self.seq, self.current, self.work, self.done = seq, current, work, done

    def run(self):
        if self.seq != self.current():
            return
        try:
            result = self.work()
        except Exception as exc:  # Reported in the window; a bad file must not stop the player.
            result = exc
        self.done.finished.emit(self.seq, result)


class UpwardComboBox(QComboBox):
    """A combo box whose list always opens above it; the player's bar sits at the window bottom."""

    def showPopup(self):
        # Qt checks this application-wide effect when it starts opening the list.
        effect = Qt.UIEffect.UI_AnimateCombo
        animated = QApplication.isEffectEnabled(effect)
        if animated:
            QApplication.setEffectEnabled(effect, False)
        try:
            super().showPopup()
        finally:
            if animated:
                QApplication.setEffectEnabled(effect, True)
        popup = self.view().window()
        top = self.mapToGlobal(QPoint(0, 0)).y() - popup.height()
        screen = self.screen().availableGeometry()
        popup.move(popup.x(), max(screen.top(), top))


class Screen(QWidget):
    """Paint playback frames, or a decoded still while stepping, letterboxed on black.

    The wheel zooms toward the cursor, a drag pans a zoomed picture and a double-click fits it again.
    With nothing to fit, a double-click asks for full screen.
    """

    zoomed = Signal(float)
    enlarged = Signal()  # Double-clicked while the whole picture is visible.
    viewed = Signal()  # Zoom or pan changed, so linked pictures can match it.
    clicked = Signal()  # A press and release without a drag.
    tag_clicked = Signal()
    changed = Signal()  # A new picture arrived; a wipe partner repaints.

    def __init__(self):
        super().__init__()
        self.frame: Optional[QImage] = None
        self.still: Optional[QImage] = None
        self.tag = ""  # Compare mode: the version shown, top left.
        self.counter = ""
        self.note = ""  # For example "ended at 1.04s" on a shorter version.
        self.framed: Optional[str] = None  # Border color in compare mode; None draws no border.
        self.other: Optional["Screen"] = None  # Wipe: the picture shown right of the divider.
        self.other_tag = ""
        self.split = 0.5
        self.splitting = False
        self.tag_rect = QRectF()
        self.pressed: Optional[QPointF] = None
        self.hint = "waiting for first render..."
        self.sketch = None  # The SketchPad that paints a note's drawing over the main picture.
        self.zoom = 1.0  # 1 fits the window.
        self.center = QPointF(0.5, 0.5)  # Relative image point shown at the middle of the screen.
        self.drag: Optional[QPointF] = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(120)

    def show_video(self, image: QImage):
        if self.still is None and not image.isNull():
            self.frame = image
            self.update()
            self.changed.emit()

    def show_still(self, image: Optional[QImage]):
        # Releasing a paused frame must not reveal an older picture while the next one decodes.
        if image is not None:
            self.frame = image
        self.still = image
        self.update()
        self.changed.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("black"))
        image = self.still if self.still is not None else self.frame
        if image is None or image.isNull():
            painter.setPen(QColor(DIM))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            self._labels(painter)
            return
        target = self.target(image)
        # Past 3x the source pixels show as sharp squares, which is what a close look wants.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, target.width() / image.width() < 3)
        other = self.other.shown_image() if self.other is not None else None
        divider = self.width() * self.split
        if other is not None:
            painter.save()
            painter.setClipRect(QRectF(0, 0, divider, self.height()))
        painter.drawImage(target, image)
        if other is not None:
            # Wipe: the partner fills the right side at the same zoom and pan.
            painter.setClipRect(QRectF(divider, 0, self.width() - divider, self.height()))
            painter.drawImage(self.target(other), other)
            painter.restore()
            painter.fillRect(QRectF(divider - 1, 0, 2, self.height()), QColor(TEXT))
            painter.setBrush(QColor(TEXT))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(divider, self.height() / 2), 6, 6)
        if self.sketch is not None:
            self.sketch.paint(painter, target)
        self._labels(painter)

    def _labels(self, painter: QPainter):
        """Compare mode: version tags, frame counters, an "ended" note and the focus frame."""
        if self.framed:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QPen(QColor(self.framed), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(1, 1, self.width() - 2, self.height() - 2))
        if not self.tag:
            return
        metrics = painter.fontMetrics()

        def badge(text: str, x: float, right: bool = False) -> QRectF:
            box = QRectF(0, 8, metrics.horizontalAdvance(text) + 16, metrics.height() + 8)
            box.moveLeft(x - box.width() if right else x)
            painter.fillRect(box, QColor(12, 13, 15, 215))
            painter.setPen(QColor(self.framed or TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
            return box

        self.tag_rect = badge(f"{self.tag}  {self.counter}".strip() + "  \u25be", 10)
        if self.other is not None and self.other_tag:
            badge(self.other_tag, self.width() - 10, right=True)
        if self.note:
            painter.setPen(QColor(AMBER))
            box = QRectF(0, self.height() - metrics.height() - 18, self.width(), metrics.height() + 8)
            painter.fillRect(QRectF(box.center().x() - 90, box.y(), 180, box.height()), QColor(12, 13, 15, 215))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, self.note)

    def match_view(self, other: "Screen"):
        """Copy another picture's zoom and pan, without signalling back."""
        if (self.zoom, self.center) != (other.zoom, other.center):
            self.zoom, self.center = other.zoom, QPointF(other.center)
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
            self.update()

    def shown_image(self) -> Optional[QImage]:
        image = self.still if self.still is not None else self.frame
        return None if image is None or image.isNull() else image

    def target(self, image: QImage) -> QRectF:
        """The picture's rectangle on screen for the current zoom and pan."""
        scale = min(self.width() / image.width(), self.height() / image.height()) * self.zoom
        w, h = image.width() * scale, image.height() * scale
        self.center = QPointF(self._clamp(self.center.x(), w, self.width()),
                              self._clamp(self.center.y(), h, self.height()))
        return QRectF(self.width() / 2 - self.center.x() * w, self.height() / 2 - self.center.y() * h, w, h)

    @staticmethod
    def _clamp(center: float, size: float, view: float) -> float:
        if size <= view:
            return 0.5  # Smaller than the window: keep it centered.
        half = view / 2 / size
        return max(half, min(1 - half, center))

    def set_zoom(self, zoom: float, anchor: Optional[QPointF] = None):
        """Zoom between 1x and 16x, keeping the image point under `anchor` in place."""
        image = self.shown_image()
        zoom = max(1.0, min(16.0, zoom))
        if image is None or zoom == self.zoom:
            return
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        before = self.target(image)
        spot = QPointF((anchor.x() - before.x()) / before.width(), (anchor.y() - before.y()) / before.height())
        self.zoom = zoom
        after = self.target(image)
        self.center = QPointF(spot.x() - (anchor.x() - self.width() / 2) / after.width(),
                              spot.y() - (anchor.y() - self.height() / 2) / after.height())
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        self.update()
        self.zoomed.emit(self.zoom)
        self.viewed.emit()

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if steps:
            self.set_zoom(self.zoom * 1.25 ** steps, event.position())
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pressed = event.position()
            if self.tag and self.tag_rect.contains(event.position()):
                self.pressed = None
                self.tag_clicked.emit()
            elif self.other is not None and abs(event.position().x() - self.width() * self.split) < 10:
                self.splitting = True
            elif self.zoom > 1:
                self.drag = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        image = self.shown_image()
        if self.splitting:
            self.split = max(0.02, min(0.98, event.position().x() / max(1, self.width())))
            self.update()
        elif self.drag is not None and image is not None:
            shown = self.target(image)
            delta = event.position() - self.drag
            self.drag = event.position()
            self.center -= QPointF(delta.x() / shown.width(), delta.y() / shown.height())
            self.update()
            self.viewed.emit()
        elif self.other is not None:
            near = abs(event.position().x() - self.width() * self.split) < 10
            self.setCursor(Qt.CursorShape.SplitHCursor if near else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if (self.pressed is not None and not self.splitting
                and (event.position() - self.pressed).manhattanLength() < 4):
            self.clicked.emit()
        self.pressed, self.splitting = None, False
        self.drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        near_split = self.other is not None and abs(event.position().x() - self.width() * self.split) < 10
        if self.zoom != 1:
            self.reset_zoom()
        elif not near_split and not (self.tag and self.tag_rect.contains(event.position())):
            self.enlarged.emit()

    def reset_zoom(self):
        if self.zoom != 1:
            self.zoom, self.center = 1.0, QPointF(0.5, 0.5)
            self.unsetCursor()
            self.update()
            self.zoomed.emit(self.zoom)
            self.viewed.emit()


def picture_box(screen: "Screen") -> tuple[int, int]:
    """The largest picture worth decoding for `screen`: its size in device pixels times its zoom."""
    ratio = screen.devicePixelRatioF() * screen.zoom
    return max(1, int(screen.width() * ratio)), max(1, int(screen.height() * ratio))


def bgr_image(pixels) -> QImage:
    height, width = pixels.shape[:2]
    if not pixels.flags.c_contiguous:
        pixels = pixels.copy()
    return QImage(pixels.data, width, height, 3 * width, QImage.Format.Format_BGR888).copy()


def make_label(text: str = "", color: str = TEXT) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {color};")
    return label


SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0)


class SpeedButton(QPushButton):
    """Show the viewing speed and change it by menu or step; amber while it is not 1x. Never saved.

    Attributes:
        rate: The chosen speed, one of `SPEEDS`.
    """

    changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setToolTip("Shift + comma (,) to slow down\nShift + period (.) to speed up\n"
                        "The video file does not change.")
        self.setFixedWidth(54)
        self.clicked.connect(self.open_menu)
        self.choose(1.0)

    def choose(self, rate: float):
        self.rate = rate
        self.setText(f"{rate:g}x")
        self.setStyleSheet(f"color: {TEXT if rate == 1 else AMBER};")
        self.changed.emit(rate)

    def step(self, delta: int):
        """Go to the next slower (-1) or faster (1) speed; the ends stay where they are."""
        self.choose(SPEEDS[max(0, min(len(SPEEDS) - 1, SPEEDS.index(self.rate) + delta))])

    def options(self) -> QMenu:
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setStyleSheet(MENU)
        for rate in reversed(SPEEDS):
            action = menu.addAction(f"{rate:g}x")
            action.setCheckable(True)
            action.setChecked(rate == self.rate)
            action.triggered.connect(lambda _=False, rate=rate: self.choose(rate))
        return menu

    def open_menu(self):
        menu = self.options()
        menu.popup(self.mapToGlobal(QPoint(0, -menu.sizeHint().height())))


class AgentLine(QWidget):
    """Say which edit the agent works in. `go` asks to show that edit, `stay` to bring the agent to the one shown."""

    go = Signal()
    stay = Signal()

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 6, 12, 0)
        self.label = QLabel()
        self.label.setStyleSheet(f"color: {AMBER};")
        self.button = QPushButton("go to the agent")
        self.button.setStyleSheet(f"color: {GREEN};")
        self.button.setToolTip("Show the edit the agent works in")
        self.button.clicked.connect(self.go)
        self.button.hide()
        self.here = QPushButton("continue here")
        self.here.setToolTip("Send the agent's next versions to the edit on screen")
        self.here.clicked.connect(self.stay)
        self.here.hide()
        row.addWidget(self.label)
        row.addWidget(self.button)
        row.addWidget(self.here)
        row.addStretch(1)

    def text(self) -> str:
        return self.label.text()

    def follow(self, session: ReviewSession):
        """Read the agent's title and phrase again. Cheap enough to poll."""
        away = session.agent_elsewhere()
        try:
            job = json.loads((Path(away or session.folder) / ".session.json").read_text(encoding="utf8"))
            status = str(job.get("message") or "")
            # The agent's phrase takes the visible place; the current task stays in the tooltip.
            line = f"{job.get('title', 'Live')} / {job.get('phrase') or status}".rstrip(" /")
        except (OSError, ValueError, AttributeError):
            line, status = "waiting for agent activity", ""
        self.setToolTip(status)
        self.button.setVisible(away is not None)
        self.here.setVisible(away is not None and session.viewed is not None)
        line = f"> You are viewing {session.title()}. The agent works in {line}" if away else f"> {line}"
        if self.label.text() != line:
            self.label.setText(line)
