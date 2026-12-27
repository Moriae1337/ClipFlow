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
    QVBoxLayout,
)

from clipflow.live.feedback import answered
from clipflow.live.soundtrack import STEP
from clipflow.live.window.widgets import JumpSlider, icon, swatch

GREEN, AMBER, BLUE, RED, DIM, TEXT = "#68E09F", "#FFC172", "#9FCBFA", "#FF9678", "#70787B", "#DCE1E3"
CHANGE = "#5DCAA5"
PLAYED, AHEAD = "#4FAF7D", "#56636A"  # Loudness before and after the handle.


def version_label(index: Optional[int]) -> str:
    """The name of a version as people and the agent count them: the first one is V01."""
    return f"V{index + 1:02d}" if index is not None else "V?"


STATUS_COLORS = dict(resolved=DIM, in_progress="#77B7FF", addressed=GREEN, needs_review=RED)


class Rail(JumpSlider):
    """The seek bar over the version's loudness, with cuts, note diamonds and In/Out."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(40)
        self.compact = False
        self.duration = 0.0
        self.levels: Sequence[float] = ()  # Loudness from 0 to 1, one per `soundtrack.STEP` seconds.
        self.cuts: list[float] = []
        self.estimated = False
        self.drawn: tuple = ()
        self.waves: dict[str, QPixmap] = {}
        self.muted = False
        self.notes: list[tuple[float, str]] = []  # (seconds, status)
        self.range: tuple[Optional[float], Optional[float]] = (None, None)
        # (start, end, broad) seconds, shown with D. Broad changes (grade, look, sound) often span the
        # whole video, so they get a faint line and do not hide the local ones.
        self.changes: list[tuple[float, float, bool]] = []

    def show_levels(self, levels: Sequence[float]):
        # One loud hit must not flatten the rest, so the loudest hundredth of the time is cut off.
        top = sorted(levels)[int(len(levels) * 0.99)] if len(levels) else 0
        self.levels, self.drawn = [min(1.0, float(level / top)) for level in levels] if top else (), ()
        self._update_tip()
        self.update()

    def set_compact(self, compact: bool):
        """Keep the slider's click and drag area taller than the full-screen track."""
        self.compact = compact
        self.setMinimumHeight(20 if compact else 40)
        self.setStyleSheet("""
            QSlider::groove:horizontal { height: 4px; border-radius: 2px; background: #56636A; }
            QSlider::sub-page:horizontal { background: #68E09F; border-radius: 2px; }
            QSlider::handle:horizontal { width: 10px; margin: -3px 0; border-radius: 5px; background: white; }
        """ if compact else "")
        self._update_tip()
        self.update()

    def show_cuts(self, cuts: list[float], estimated: bool):
        self.cuts, self.estimated = cuts, estimated
        self._update_tip()
        self.update()

    def _update_tip(self):
        tips = []
        if self.levels and not self.compact:
            tips.append("Sound: the taller, the louder.")
        if self.cuts:
            tips.append("Short ticks mark estimated cuts." if self.estimated else "Ticks mark cuts.")
            tips.append("Alt + Left / Right jumps between cuts.")
        self.setToolTip(" ".join(tips))

    def show_muted(self, muted: bool):
        self.muted = muted
        self.update()

    def _x(self, seconds: float) -> float:
        return 3 + (self.width() - 6) * seconds / self.duration

    def _wave(self, color: str) -> QPixmap:
        """Cache the loudness until the waveform or the rail changes."""
        size = self.size() * self.devicePixelRatio()
        key = (size.width(), size.height(), self.duration)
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

    def _paint_sound(self, painter: QPainter):
        """Show the loudness behind the groove, green where already played, all gray while muted."""
        played = int(self._x(self.value() / 1000))
        painter.drawPixmap(0, 0, self._wave(AHEAD))
        if self.muted:
            return
        painter.setClipRect(0, 0, played, self.height())
        painter.drawPixmap(0, 0, self._wave(PLAYED))

    def paintEvent(self, event):
        if self.duration > 0 and not self.compact:
            painter = QPainter(self)
            self._paint_sound(painter)
            painter.end()
        super().paintEvent(event)
        if self.duration <= 0:
            return
        painter = QPainter(self)
        tick = QColor("#687479" if self.estimated else "#98A6AB")
        height = 3 if self.estimated else 5
        for cut in self.cuts:
            painter.fillRect(round(self._x(cut)), self.height() - height - 1, 1, height, tick)
        if self.compact:
            painter.end()
            return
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
        painter.end()


class NotePanel(QFrame):
    """List notes (N) or write one for the current frame or range (M).

    Resolved notes leave the list; the "resolved" button brings them back, for example to reopen one.
    """

    selected = Signal(dict)
    changed = Signal()  # Opened, closed or describing another note, so its drawing can follow.
    tool_picked = Signal(str)  # "pen", "arrow", or empty when drawing is switched off.

    def __init__(self, viewer=None):
        super().__init__()
        self.viewer = viewer
        self.stamp: Optional[int] = None
        self.target: Optional[tuple[dict, int, int]] = None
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
        self.compare_button = self._button("compare", TEXT, self.compare_note)
        self.original_button = self._button("original", TEXT, self.open_original)
        self.original_button.setToolTip("Go to the version and frame the note was written on")
        self.decision = self._button("resolve", GREEN, self.decide)
        self.finished = QPushButton()
        self.finished.setCheckable(True)
        self.finished.setToolTip("Show or hide resolved notes")
        self.finished.toggled.connect(lambda _: self._list(self.note()))
        self.close_button = self._button("close", TEXT, self.close_notes)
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
        self.comment.returnPressed.connect(self.save_comment)
        self.save_button = self._button("save", GREEN, self.save_comment)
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
        self.library = self._button("", TEXT, lambda: self.viewer.toggle_panel("library"))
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
            chip: QPushButton = self._button(f"+ {title[:40]}  \u00d7", GREEN, lambda: self._detach(chip))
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

    def close_notes(self):
        self.writing = False
        self.comment.setText("")
        for chip, _ in self.attached:
            self._detach(chip)
        self.hide()
        self.changed.emit()
        self.viewer.versions.setEnabled(True)
        self.viewer.setFocus()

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
        waiting = self.revisions.get(note["revision"]) == max(self.revisions.values(), default=None)
        self.compare_button.setEnabled(not waiting)
        self.compare_button.setToolTip("No newer version to compare with yet" if waiting else
                                       "This version and the newest one side by side; press again to go back")
        self.decision.setText("reopen" if note["status"] == "resolved" else "resolve")
        current = current if current is not None else getattr(self, "current_revision", None)
        if note["revision"] == current:
            where = "original"
        elif note.get("suggestion"):
            where = f"written on {version_label(self.revisions.get(note['revision']))}, here likely F{note['suggestion']['frame']}"
        else:
            where = f"written on {version_label(self.revisions.get(note['revision']))}"
        self.title.setText(f"{note['status']}  /  {where}")
        body = note["text"] + (f"  [drawing on F{note['sketch']['frame']}]" if note.get("sketch") else "") + (f"\nagent > {note['reply']}" if note.get("reply") else "")
        self.body.setText(body)

    def store_stamp(self) -> Optional[int]:
        try:
            return (self.viewer.session.folder / ".feedback.sqlite3").stat().st_mtime_ns
        except OSError:
            return None

    def show_rows(self, notes: list, select: Optional[int] = None):
        waiting = sum(1 for note in notes if note.get("status") != "resolved")
        self.viewer.notes.setText(f"notes {waiting}")
        self.viewer.notes.setStyleSheet(f"color: {TEXT if waiting else '#464D50'};")
        self.current_revision = self.viewer.current and self.viewer.current["id"]
        versions = {item["id"]: index for index, item in enumerate(self.viewer.items)}
        self.update_notes(notes, versions, select)
        self.viewer.change_panel.show_answers()
        self.viewer.draw_rail()

    def sync(self):
        """Reload notes when the store changes, for example after an agent reply."""
        if not self.viewer.meta or self.viewer.current is None:
            return
        stamp = self.store_stamp()
        if stamp == self.stamp:
            return
        self.stamp = stamp
        revision = self.viewer.current["id"]
        request = dict(action="notes", revision=revision)
        self.viewer.request(request, lambda result: self.show_rows(result["notes"]))
        folder, viewed = self.viewer.session.folder, self.viewer.session.viewed
        self.viewer.run_job("answered", lambda: answered(folder, viewed), self.viewer.change_panel.show_answered)

    def note_frame(self, note: dict) -> Optional[int]:
        if self.viewer.current and note["revision"] == self.viewer.current["id"]:
            return note["frame"]
        if note.get("suggestion"):
            return note["suggestion"]["frame"]
        return None

    def toggle_notes(self):
        for name, panel in self.viewer.panels.items():
            if not panel.isHidden():
                self.viewer.toggle_panel(name)
                if not self.isHidden():
                    return
                break
        if not self.isHidden() and not self.writing:
            self.close_notes()
        else:
            self.show_notes()

    def show_notes(self):
        if not self.viewer.meta or self.writing:
            return
        self.viewer.latest.setChecked(False)
        self.current_revision = self.viewer.current["id"]
        self.viewer.close_strips(self)
        self.open_list()

    def write_note(self):
        if not self.viewer.meta or self.writing:
            return
        self.viewer.latest.setChecked(False)
        self.viewer.player.step(0)
        first = last = self.viewer.player.frame
        if None not in self.viewer.player.range:
            first, last = self.viewer.player.range
        self.target = (self.viewer.current, first, last)
        self.viewer.versions.setEnabled(False)
        self.viewer.close_strips(self)
        self.open_editor(f"{version_label(self.viewer.versions.currentIndex())}  F{first}-{last}")

    def moment(self) -> str:
        """Where a note started now would go, such as "F12" or "F12-30"; empty without a video or inside a note."""
        if not self.viewer.meta or self.writing:
            return ""
        first, last = self.viewer.player.range
        return f"F{self.viewer.player.frame}" if None in (first, last) else f"F{first}-{last}"

    def attach_item(self, title: str, request: str):
        """Attach a Library item to the note being written, or to a new one on this frame."""
        if not self.viewer.meta:
            self.viewer.show_message("Open a version first.")
            return
        self.viewer.toggle_panel("library")
        self.write_note()
        self.attach(title, request)

    def save_comment(self):
        text = self.words()
        if not self.target:
            return
        if not text:
            self.body.setText("Enter a comment before saving.")
            return
        item, first, last = self.target
        if item is not self.viewer.current:
            self.body.setText("Version changed. Recheck the spot.")
            return
        request = dict(action="add", revision=item["id"], frame=first, end=last, text=text,
                       sketch=self.viewer.sketch.result())

        def saved(result):
            self.close_notes()
            self.show_rows(result["notes"])
            here = self.viewer.session.agent_elsewhere() is None
            self.viewer.show_message("Saved. The agent reads it at its next review." if here else
                                     "Saved. The agent works in another edit; it reads this once it works here again.")

        self.viewer.request(request, saved, self.body.setText)

    def decide(self):
        note = self.note()
        if not note:
            return
        status = "pending" if note["status"] == "resolved" else "resolved"
        request = dict(action="decision", revision=self.viewer.current["id"], id=note["id"], version=note["version"],
                       status=status)
        self.viewer.request(request, lambda result: self.show_rows(result["notes"], note["id"]))

    def open_original(self):
        note = self.note()
        if not note:
            return
        index = self.viewer.version_index(note["revision"])
        if index is not None:
            self.viewer.player.media.pause()
            if self.viewer.comparison.followers:
                self.viewer.comparison.end()
            self.viewer.latest.setChecked(False)
            self.viewer.select(index, (note.get("sketch") or note)["seconds"])

    def compare_note(self):
        """Put the version a note was written on beside the newest one, at the note's moment; again to go back."""
        note = self.note()
        if not note:
            return
        window, last = self.viewer, len(self.viewer.items) - 1
        index = window.version_index(note["revision"])
        if index is None:
            window.show_message("The version of this note is gone.")
            return
        if index == last:
            return  # The panel says so and disables the button.
        if window.comparison.shows(window.items[index], window.items[last]):
            window.comparison.end()
            return
        window.player.media.pause()
        if window.comparison.followers:
            window.comparison.end()
        window.select(last, note["seconds"])
        window.comparison.beside(window.items[index])

    def move_note(self, direction: int):
        here = self.viewer.player.frame
        options = [(abs(at - here), at, note["id"]) for note in self.notes
                   if (at := self.note_frame(note)) is not None and (at - here) * direction > 0]
        if not options:
            self.viewer.show_message("No more notes this way. N lists all.")
            return
        _, at, key = min(options)
        self.viewer.player.step(at - here)
        self.show_notes()
        self.select_id(key)
