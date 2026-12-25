"""Review notes for the Qt player: the seek rail with marks and the note panel."""

from typing import Optional, Sequence

from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolTip,
    QVBoxLayout,
)

from clipflow.live.soundtrack import STEP
from clipflow.live.window.widgets import JumpSlider, icon, swatch

GREEN, AMBER, BLUE, RED, DIM, TEXT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#70787B", "#DCE1E3"
CHANGE = "#5DCAA5"
PLACED, PLAYED, AHEAD = "#C3A5F2", "#2F5C46", "#293033"  # Placed sounds; loudness before and after the handle.


def version_label(index: Optional[int]) -> str:
    """The name of a version as people and the agent count them: the first one is V01."""
    return f"V{index + 1:02d}" if index is not None else "V?"


STATUS_COLORS = dict(resolved=DIM, in_progress="#77B7FF", addressed=GREEN, needs_review=RED)


class Rail(JumpSlider):
    """The seek bar over the version's loudness, with cuts, placed sounds, note diamonds, In/Out and the agent."""

    to_agent = Signal(float)  # Seconds, when the agent's triangle is clicked.
    to_sound = Signal(float)  # Seconds, when the mark of a placed sound is clicked.

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(40)
        self.setMouseTracking(True)
        self.duration = 0.0
        self.levels: Sequence[float] = ()  # Loudness from 0 to 1, one per `soundtrack.STEP` seconds.
        self.cuts: list[float] = []
        self.sounds: list[dict] = []  # Name, start and end in seconds, in order of start.
        self.hovered: list[dict] = []
        self.drawn: tuple = ()
        self.waves: dict[str, QPixmap] = {}
        self.notes: list[tuple[float, str]] = []  # (seconds, status)
        self.range: tuple[Optional[float], Optional[float]] = (None, None)
        self.agent: Optional[float] = None
        # (start, end, broad) seconds, shown with D. Broad changes (grade, look, sound) often span the
        # whole video, so they get a faint line and do not hide the local ones.
        self.changes: list[tuple[float, float, bool]] = []

    def show_levels(self, levels: Sequence[float]):
        # One loud hit must not flatten the rest, so the loudest hundredth of the time is cut off.
        top = sorted(levels)[int(len(levels) * 0.99)] if len(levels) else 0
        self.levels, self.drawn = [min(1.0, float(level / top)) for level in levels] if top else (), ()
        self.update()

    def show_sounds(self, sounds: list[dict]):
        self.sounds, self.hovered = sounds, []
        self.update()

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
        if event.button() == Qt.MouseButton.LeftButton and (group := self._sounds_at(point)):
            self.to_sound.emit(group[0]["start"])
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        group = [] if self.isSliderDown() else self._sounds_at(event.position())
        if group != self.hovered:
            self.hovered = group
            QToolTip.showText(event.globalPosition().toPoint(), "\n".join(self._describe(s) for s in group), self)
            self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.hovered = []
        self.update()

    @staticmethod
    def _describe(sound: dict) -> str:
        end = f"-{sound['end']:.1f}" if sound["end"] > sound["start"] else ""
        return f"{sound['name']}  {sound['start']:.1f}{end} s"

    def _groups(self) -> list[list[dict]]:
        """Join sounds whose marks would touch."""
        groups: list[list[dict]] = []
        for sound in self.sounds if self.duration > 0 else ():
            if sound["start"] >= self.duration:
                continue
            if groups and self._x(sound["start"]) - self._x(groups[-1][0]["start"]) < 9:
                groups[-1].append(sound)
            else:
                groups.append([sound])
        return groups

    def _sounds_at(self, point: QPointF) -> list[dict]:
        if point.y() > 9:
            return []
        return next((g for g in self._groups() if abs(point.x() - self._x(g[0]["start"])) <= 5), [])

    def _wave(self, color: str) -> QPixmap:
        """Draw the loudness and the cuts in one color; kept until something in the picture changes."""
        size = self.size() * self.devicePixelRatio()
        key = (size.width(), size.height(), self.duration, tuple(self.cuts))
        if key != self.drawn:
            self.drawn, self.waves = key, {}
        if color not in self.waves:
            picture = QPixmap(size)
            picture.setDevicePixelRatio(self.devicePixelRatio())
            picture.fill(Qt.GlobalColor.transparent)
            painter = QPainter(picture)
            middle, room = self.height() / 2, self.height() / 2 - 8
            step = self.duration / max(1, self.width() - 6) / STEP
            for column in range(self.width() - 6):
                first = int(column * step)
                if first >= len(self.levels):
                    break
                level = float(max(self.levels[first:max(first + 1, int((column + 1) * step))]))
                tall = round(level ** 1.5 * room)  # The curve keeps beats apart from the steady part of a song.
                painter.fillRect(column + 3, int(middle) - tall, 1, 2 * tall, QColor(color))
            for cut in self.cuts:
                painter.fillRect(int(self._x(cut)), int(middle + room) + 2, 1, 4, QColor(DIM))
            painter.end()
            self.waves[color] = picture
        return self.waves[color]

    def _paint_sound(self, painter: QPainter):
        """Show the loudness behind the groove, brighter where already played."""
        played = int(self._x(self.value() / 1000))
        painter.drawPixmap(0, 0, self._wave(AHEAD))
        painter.setClipRect(0, 0, played, self.height())
        painter.drawPixmap(0, 0, self._wave(PLAYED))

    def _paint_marks(self, painter: QPainter):
        for sound in self.hovered:
            first = self._x(sound["start"])
            last = self._x(min(sound["end"], self.duration))
            painter.fillRect(int(first), 1, max(1, int(last - first)), 2, QColor(PLACED))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PLACED))
        for group in self._groups():
            x, wide = self._x(group[0]["start"]), 4 if len(group) == 1 else 6
            painter.drawPolygon(QPolygonF([QPointF(x - wide, 1), QPointF(x + wide, 1), QPointF(x, 8)]))

    def paintEvent(self, event):
        if self.duration > 0:
            painter = QPainter(self)
            self._paint_sound(painter)
            painter.end()
        super().paintEvent(event)
        if self.duration <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_marks(painter)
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
    """List notes (N) or write one for the current frame or range (M).

    Resolved notes leave the list; the "resolved" button brings them back, for example to reopen one.
    """

    save = Signal(str)
    decide = Signal(dict)
    original = Signal(dict)
    compare = Signal(dict)
    selected = Signal(dict)
    changed = Signal()  # Opened, closed or describing another note, so its drawing can follow.
    tool_picked = Signal(str)  # "pen", "arrow", or empty when drawing is switched off.
    browse = Signal()  # Open the Library to attach something.
    dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"NotePanel {{ border-left: 2px solid {GREEN}; }}"
                           f" QLineEdit {{ background: #181B1E; border: 1px solid #464D50; padding: 5px; color: white; }}"
                           f" QLineEdit:focus {{ border-color: {GREEN}; }}")
        self.writing = False
        self.every: list[dict] = []
        self.notes: list[dict] = []  # The ones listed now.
        self.revisions: dict[str, int] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        controls = QHBoxLayout()
        self.list = QComboBox()
        # A long note must not widen the window and push the buttons and picture off screen.
        self.list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.list.setMinimumContentsLength(20)
        self.list.view().setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.currentIndexChanged.connect(self._picked)
        self.compare_button = self._button("compare", TEXT, lambda: self._emit(self.compare))
        self.original_button = self._button("original", TEXT, lambda: self._emit(self.original))
        self.decision = self._button("resolve", GREEN, lambda: self._emit(self.decide))
        self.finished = QPushButton()
        self.finished.setCheckable(True)
        self.finished.setToolTip("Show or hide resolved notes")
        self.finished.toggled.connect(lambda _: self._list(self.note()))
        self.close_button = self._button("close", TEXT, self.dismissed.emit)
        self.close_button.setToolTip("Esc")
        controls.addWidget(self.list, 1)
        for widget in (self.compare_button, self.original_button, self.decision, self.finished, self.close_button):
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
        self.comment.returnPressed.connect(lambda: self.save.emit(self.words()))
        self.save_button = self._button("save", GREEN, lambda: self.save.emit(self.words()))
        self.save_button.setToolTip("Enter")
        self.tools = {}
        for tool, tip in (("pen", "Draw on this frame; click again to move the zoomed picture"),
                          ("arrow", "Drag an arrow on this frame")):
            widget = self.tools[tool] = self._button("", TEXT, lambda on, key=tool: self.tool_picked.emit(key if on else ""))
            widget.setIcon(icon(tool, lit=GREEN))
            widget.setCheckable(True)
            widget.setToolTip(tip)
        self.color = self._button("", TEXT, lambda: None)
        self.color.setToolTip("Pick the colour of the next strokes")
        self.undo = self._button("", TEXT, lambda: None)
        self.undo.setIcon(icon("undo"))
        self.undo.setToolTip("Remove the last stroke (Ctrl+Z)")
        self.library = self._button("", TEXT, self.browse.emit)
        self.library.setIcon(icon("library"))
        self.library.setToolTip("Attach a shot, a song, an effect or a sound (Ctrl+L)")
        for widget in (*self.tools.values(), self.color, self.undo, self.library):
            widget.setIconSize(QSize(17, 17))
            widget.setAccessibleName(widget.toolTip())
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Typing continues after a stroke.
            editor.addWidget(widget)
        editor.addWidget(self.comment, 1)
        editor.addWidget(self.save_button)
        self.editor = QFrame()
        self.editor.setLayout(editor)
        editor.setContentsMargins(0, 0, 0, 0)
        self.attached: list[tuple[QPushButton, str]] = []  # Each chip and the words it adds to the note.
        self.chips = QHBoxLayout()
        self.chips.addStretch(1)
        column.addLayout(self.chips)
        column.addWidget(self.editor)
        self.hide()

    @staticmethod
    def _button(text, color, slot) -> QPushButton:
        widget = QPushButton(text)
        widget.setStyleSheet(f"color: {color};")
        widget.clicked.connect(slot)
        return widget

    def show_tools(self, tool: Optional[str], color: str, drawn: bool):
        """Light the tool and colour in use and enable undo once something is drawn."""
        for key, widget in self.tools.items():
            widget.setChecked(key == tool)
        self.color.setIcon(swatch(color))
        self.undo.setEnabled(drawn)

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
        self.finished.setVisible(self._resolved() > 0)
        self.editor.hide()
        self.show()
        self.describe()

    def open_editor(self, title: str):
        self.writing = True
        for widget in (self.list, self.compare_button, self.original_button, self.decision, self.finished):
            widget.hide()
        self.editor.show()
        self.title.setText(title)
        self.body.setText("")
        self.comment.setText("")  # Unlike clear(), also forgets what undo could bring back.
        self.show()
        self.comment.setFocus()
        self.changed.emit()

    def attach(self, title: str, request: str):
        """Hang a Library item on the note being written; clicking its chip takes it off."""
        if request not in [text for _, text in self.attached]:
            chip = self._button(f"+ {title[:40]}  \u00d7", GREEN, lambda: self._detach(chip))
            chip.setToolTip("Click to remove")
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.attached.append((chip, request))
            self.chips.insertWidget(len(self.attached) - 1, chip)
        self.comment.setFocus()

    def _detach(self, chip: QPushButton):
        self.attached = [row for row in self.attached if row[0] is not chip]
        chip.hide()  # Leaves the row at once; Qt deletes it after this click.
        chip.deleteLater()

    def words(self) -> str:
        """The comment as the agent reads it, with every attached item named."""
        return " ".join(filter(None, [self.comment.text().strip(), *(f"[{text}]" for _, text in self.attached)]))

    def close_panel(self):
        self.writing = False
        self.comment.setText("")
        for chip, _ in self.attached:
            self._detach(chip)
        self.hide()
        self.changed.emit()

    def update_notes(self, notes: list[dict], versions: dict[str, int], select: Optional[int] = None):
        chosen = {"id": select} if select is not None else self.note()
        self.every, self.revisions = notes, versions
        self._list(chosen)

    def _resolved(self) -> int:
        return sum(note["status"] == "resolved" for note in self.every)

    def _list(self, chosen: Optional[dict]):
        """Fill the list; when `chosen` has left it, the next note takes its place."""
        place = self.list.currentIndex()
        self.notes = [note for note in self.every if self.finished.isChecked() or note["status"] != "resolved"]
        self.finished.setText(f"resolved {self._resolved()}")
        self.finished.setStyleSheet(f"color: {GREEN if self.finished.isChecked() else DIM};")
        self.finished.setVisible(not self.writing and self._resolved() > 0)
        self.list.blockSignals(True)
        self.list.clear()
        for row in self.notes:
            span = f"F{row['frame']}" + (f"-{row['end_frame']}" if row["end_frame"] != row["frame"] else "")
            version = self.revisions.get(row["revision"])
            self.list.addItem(f"{version_label(version)}  {span}  {row['status']}  {row['text']}")
        last = len(self.notes) - 1
        left = chosen is not None and any(row["id"] == chosen["id"] for row in self.every)
        index = next((i for i, row in enumerate(self.notes) if chosen and row["id"] == chosen["id"]),
                     min(place, last) if left and place >= 0 else last)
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
        self.changed.emit()
        for widget in (self.compare_button, self.original_button, self.decision):
            widget.setEnabled(bool(note))
        if not note:
            self.title.setText("All notes are resolved. M adds one." if self.every else "No notes yet. M adds one.")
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
        body = note["text"] + (f"  [drawing on F{note['sketch']['frame']}]" if note.get("sketch") else "") + (f"\nagent > {note['reply']}" if note.get("reply") else "")
        self.body.setText(body)
