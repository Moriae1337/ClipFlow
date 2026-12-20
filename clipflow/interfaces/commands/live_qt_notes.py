"""Review notes for the Qt player: the seek rail with marks and the note panel."""

from typing import Optional

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from clipflow.interfaces.commands.live_qt_panels import JumpSlider

GREEN, AMBER, BLUE, RED, DIM, TEXT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#70787B", "#DCE1E3"
CHANGE = "#5DCAA5"
STATUS_COLORS = dict(resolved=DIM, in_progress="#77B7FF", addressed=GREEN, needs_review=RED)


class Rail(JumpSlider):
    """The seek bar, with note diamonds, the In/Out range and the agent's last position."""

    to_agent = Signal(float)  # Seconds, when the agent's triangle is clicked.

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(22)
        self.duration = 0.0
        self.notes: list[tuple[float, str]] = []  # (seconds, status)
        self.range: tuple[Optional[float], Optional[float]] = (None, None)
        self.agent: Optional[float] = None
        # (start, end, broad) seconds, shown with D. Broad changes (grade, look, sound) often span the
        # whole video, so they get a faint line and do not hide the local ones.
        self.changes: list[tuple[float, float, bool]] = []

    def _x(self, seconds: float) -> float:
        return 3 + (self.width() - 6) * seconds / self.duration

    def mousePressEvent(self, event):
        # The triangle sits under the groove; a click on it lands exactly on the agent's frame.
        point = event.position()
        if (event.button() == Qt.MouseButton.LeftButton and self.agent is not None and self.duration > 0
                and point.y() >= self.height() - 8 and abs(point.x() - self._x(self.agent)) <= 6):
            self.to_agent.emit(self.agent)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.duration <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = self.height() / 2
        faint = QColor(CHANGE)
        faint.setAlpha(80)
        for first, last, broad in sorted(self.changes, key=lambda c: not c[2]):
            x = self._x(first)
            width = max(3, int(self._x(last) - x))
            if broad:
                painter.fillRect(int(x), int(middle + 7), width, 2, faint)
            else:
                painter.fillRect(int(x), int(middle + 3), width, 4, QColor(CHANGE))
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
        if self.agent is not None:
            x = self._x(self.agent)
            painter.setBrush(QColor(AMBER))
            painter.drawPolygon(QPolygonF([QPointF(x - 5, self.height()), QPointF(x + 5, self.height()),
                                           QPointF(x, self.height() - 7)]))
        painter.end()


class NotePanel(QFrame):
    """List notes (N) or write one for the current frame or range (M)."""

    save = Signal(str)
    decide = Signal(dict)
    original = Signal(dict)
    compare = Signal(dict)
    selected = Signal(dict)
    dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"NotePanel {{ border-left: 2px solid {GREEN}; }}"
                           f" QLineEdit {{ background: #181B1E; border: 1px solid #464D50; padding: 5px; color: white; }}"
                           f" QLineEdit:focus {{ border-color: {GREEN}; }}")
        self.writing = False
        self.notes: list[dict] = []
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        controls = QHBoxLayout()
        self.list = QComboBox()
        self.list.currentIndexChanged.connect(self._picked)
        self.compare_button = self._button("compare", TEXT, lambda: self._emit(self.compare))
        self.original_button = self._button("original", TEXT, lambda: self._emit(self.original))
        self.decision = self._button("resolve", GREEN, lambda: self._emit(self.decide))
        self.close_button = self._button("close", TEXT, self.dismissed.emit)
        self.close_button.setToolTip("Esc")
        controls.addWidget(self.list, 1)
        for widget in (self.compare_button, self.original_button, self.decision, self.close_button):
            controls.addWidget(widget)
        column.addLayout(controls)
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {GREEN};")
        self.title.setWordWrap(True)
        self.body = QLabel()
        self.body.setStyleSheet(f"color: {TEXT};")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column.addWidget(self.title)
        column.addWidget(self.body)
        editor = QHBoxLayout()
        self.comment = QLineEdit()
        self.comment.setMaxLength(2000)
        self.comment.setPlaceholderText("What should change here?")
        self.comment.returnPressed.connect(lambda: self.save.emit(self.comment.text()))
        self.save_button = self._button("save", GREEN, lambda: self.save.emit(self.comment.text()))
        self.save_button.setToolTip("Enter")
        editor.addWidget(self.comment, 1)
        editor.addWidget(self.save_button)
        self.editor = QFrame()
        self.editor.setLayout(editor)
        editor.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.editor)
        self.hide()

    @staticmethod
    def _button(text, color, slot) -> QPushButton:
        widget = QPushButton(text)
        widget.setStyleSheet(f"color: {color};")
        widget.clicked.connect(slot)
        return widget

    def note(self) -> Optional[dict]:
        index = self.list.currentIndex()
        return self.notes[index] if 0 <= index < len(self.notes) else None

    def _emit(self, signal):
        note = self.note()
        if note:
            signal.emit(note)

    def open_list(self):
        self.writing = False
        for widget in (self.list, self.compare_button, self.original_button, self.decision):
            widget.show()
        self.editor.hide()
        self.show()
        self.describe()

    def open_editor(self, title: str):
        self.writing = True
        for widget in (self.list, self.compare_button, self.original_button, self.decision):
            widget.hide()
        self.editor.show()
        self.title.setText(title)
        self.body.setText("")
        self.comment.clear()
        self.show()
        self.comment.setFocus()

    def close_panel(self):
        self.writing = False
        self.comment.clear()
        self.hide()

    def update_notes(self, notes: list[dict], versions: dict[str, int], select: Optional[int] = None):
        chosen = select if select is not None else (self.note() or {}).get("id")
        self.notes = notes
        self.list.blockSignals(True)
        self.list.clear()
        for row in notes:
            span = f"F{row['frame']}" + (f"-{row['end_frame']}" if row["end_frame"] != row["frame"] else "")
            version = versions.get(row["revision"])
            self.list.addItem(f"V{version if version is not None else '?'}  {span}  {row['status']}  {row['text']}")
        index = next((i for i, row in enumerate(notes) if row["id"] == chosen), len(notes) - 1)
        self.list.setCurrentIndex(index)
        self.list.blockSignals(False)
        if not self.writing:
            self.describe()

    def select_id(self, key: int):
        index = next((i for i, row in enumerate(self.notes) if row["id"] == key), -1)
        if index >= 0:
            self.list.setCurrentIndex(index)

    def _picked(self, _):
        if not self.writing:
            self.describe()
            note = self.note()
            if note:
                self.selected.emit(note)

    def describe(self, current: Optional[str] = None):
        note = self.note()
        for widget in (self.compare_button, self.original_button, self.decision):
            widget.setEnabled(bool(note))
        if not note:
            self.title.setText("No notes yet. M adds one.")
            self.body.setText("")
            return
        self.decision.setText("reopen" if note["status"] == "resolved" else "resolve")
        current = current if current is not None else getattr(self, "current_revision", None)
        if note["revision"] == current:
            where = "original"
        elif note.get("suggestion"):
            where = f"possible match F{note['suggestion']['frame']} - verify"
        else:
            where = "original only - no unique match"
        self.title.setText(f"{note['status']}  /  {where}")
        body = note["text"] + (f"\nagent > {note['reply']}" if note.get("reply") else "")
        self.body.setText(body)
