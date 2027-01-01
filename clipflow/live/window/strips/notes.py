"""List and write review notes."""

from typing import Any, Callable, Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from clipflow.live.review.feedback import DB, answered
from clipflow.live.window.ui.icons import icon, swatch
from clipflow.live.window.ui.style import ACCENT, DIM, GREEN, TEXT
from clipflow.live.window.ui.widgets import note_location, version_label


class NotePanel(QFrame):
    """List notes (N) or write one for the current frame or range (M).

    Resolved notes leave the list; the "resolved" button brings them back, for example to reopen one.
    """

    changed = Signal()  # Opened, closed or describing another note, so its drawing can follow.
    tool_picked = Signal(str)  # "pen", "arrow", or empty when drawing is switched off.

    def __init__(self, viewer: Any = None) -> None:
        super().__init__()
        self.viewer = viewer
        self.stamp: Optional[int] = None
        self.target: Optional[tuple[dict, int, int]] = None
        self.setStyleSheet(f"NotePanel {{ border-left: 2px solid {ACCENT}; }}"
                           f" QLineEdit {{ background: palette(base); border: 1px solid #464D50; padding: 5px; color: white; }}"
                           f" QLineEdit:focus {{ border-color: {ACCENT}; }}")
        self.writing = False
        self.every: list[dict] = []
        self.notes: list[dict] = []  # The ones listed now.
        self.revisions: dict[str, int] = {}
        self.current_revision: Optional[str] = None
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        column.addLayout(self._build_list_row())
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {ACCENT};")
        self.title.setWordWrap(True)
        self.body = QLabel()
        self.body.setStyleSheet(f"color: {TEXT};")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column.addWidget(self.title)
        column.addWidget(self.body)
        self.attached: list[tuple[QPushButton, str]] = []  # Each chip and the words it adds to the note.
        self.chips = QHBoxLayout()
        self.chips.addStretch(1)
        column.addLayout(self.chips)
        self.editor = self._build_editor()
        column.addWidget(self.editor)
        self.hide()

    def _build_list_row(self) -> QHBoxLayout:
        """Make the list of notes and the buttons for the picked one."""
        controls = QHBoxLayout()
        self.list = QComboBox()
        # A long note must not widen the window and push the buttons and picture off screen.
        self.list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.list.setMinimumContentsLength(20)
        self.list.view().setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.currentIndexChanged.connect(self.describe)
        self.compare_button = self._button("compare", TEXT, self.compare_note)
        self.original_button = self._button("original", TEXT, self.open_original)
        self.original_button.setToolTip("Go to the version and frame the note was written on")
        self.decision = self._button("resolve", ACCENT, self.decide)
        self.finished = QPushButton()
        self.finished.setCheckable(True)
        self.finished.setToolTip("Show or hide resolved notes")
        self.finished.toggled.connect(lambda _: self._list(self.note()))
        self.close_button = self._button("close", TEXT, self.close_notes)
        self.close_button.setToolTip("Esc")
        controls.addWidget(self.list, 1)
        for widget in (self.compare_button, self.original_button, self.decision, self.finished, self.close_button):
            controls.addWidget(widget)
        return controls

    def _build_editor(self) -> QFrame:
        """Make the drawing tools and the field for a new note."""
        frame = QFrame()
        editor = QHBoxLayout(frame)
        editor.setContentsMargins(0, 0, 0, 0)
        self.comment = QLineEdit()
        self.comment.setMaxLength(2000)
        self.comment.setPlaceholderText("What should change here?")
        self.comment.returnPressed.connect(self.save_comment)
        self.save_button = self._button("save", ACCENT, self.save_comment)
        self.save_button.setToolTip("Enter")
        self.tools = {}
        for tool, tip in (("pen", "Draw on this frame; click again to move the zoomed picture"),
                          ("arrow", "Drag an arrow on this frame")):
            widget = self.tools[tool] = self._button("", TEXT, lambda on, key=tool: self.tool_picked.emit(key if on else ""))
            widget.setIcon(icon(tool, lit=GREEN))
            widget.setCheckable(True)
            widget.setToolTip(tip)
        self.color = self._button("", TEXT)
        self.color.setToolTip("Pick the colour of the next strokes")
        self.undo = self._button("", TEXT)
        self.undo.setIcon(icon("undo"))
        self.undo.setToolTip("Remove the last stroke (Ctrl+Z)")
        self.library = self._button("", TEXT, lambda: self.viewer.panels.toggle("library"))
        self.library.setIcon(icon("library"))
        self.library.setToolTip("Attach a shot, a song, an effect or a sound (Ctrl+L)")
        for widget in (*self.tools.values(), self.color, self.undo, self.library):
            widget.setIconSize(QSize(17, 17))
            widget.setAccessibleName(widget.toolTip())
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Typing continues after a stroke.
            editor.addWidget(widget)
        editor.addWidget(self.comment, 1)
        editor.addWidget(self.save_button)
        return frame

    @staticmethod
    def _button(text: str, color: str, slot: Optional[Callable] = None) -> QPushButton:
        widget = QPushButton(text)
        widget.setStyleSheet(f"color: {color};")
        if slot is not None:
            widget.clicked.connect(slot)
        return widget

    def show_tools(self, tool: Optional[str], color: str, drawn: bool) -> None:
        """Light the tool and colour in use and enable undo once something is drawn."""
        for key, widget in self.tools.items():
            widget.setChecked(key == tool)
        self.color.setIcon(swatch(color))
        self.undo.setEnabled(drawn)

    def note(self) -> Optional[dict]:
        """Return the open note, or None."""
        index = self.list.currentIndex()
        return self.notes[index] if 0 <= index < len(self.notes) else None

    def open_list(self) -> None:
        """Show the list of notes."""
        self.writing = False
        for widget in (self.list, self.compare_button, self.original_button, self.decision):
            widget.show()
        self.finished.setVisible(self._resolved() > 0)
        self.editor.hide()
        self.show()
        self.describe()

    def open_editor(self, title: str) -> None:
        """Show the field for a new note."""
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

    def attach(self, title: str, request: str) -> None:
        """Hang a Library item on the note being written; clicking its chip takes it off."""
        if request not in [text for _, text in self.attached]:
            chip: QPushButton = self._button(f"+ {title[:40]}  \u00d7", ACCENT, lambda: self._detach(chip))
            chip.setToolTip("Click to remove")
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.attached.append((chip, request))
            self.chips.insertWidget(len(self.attached) - 1, chip)
        self.comment.setFocus()

    def _detach(self, chip: QPushButton) -> None:
        self.attached = [row for row in self.attached if row[0] is not chip]
        chip.hide()  # Leaves the row at once; Qt deletes it after this click.
        chip.deleteLater()

    def words(self) -> str:
        """The comment as the agent reads it, with every attached item named."""
        return " ".join(filter(None, [self.comment.text().strip(), *(f"[{text}]" for _, text in self.attached)]))

    def close_notes(self) -> None:
        """Close the panel and drop an unsaved note."""
        self.writing = False
        self.comment.setText("")
        for chip, _ in self.attached:
            self._detach(chip)
        self.hide()
        self.changed.emit()
        self.viewer.versions.setEnabled(True)
        self.viewer.setFocus()

    def update_notes(self, notes: list[dict], versions: dict[str, int], select: Optional[int] = None) -> None:
        """Show these notes and keep the selection, or select the note `select`."""
        chosen = {"id": select} if select is not None else self.note()
        self.every, self.revisions = notes, versions
        self._list(chosen)

    def _resolved(self) -> int:
        return sum(note["status"] == "resolved" for note in self.every)

    def _list(self, chosen: Optional[dict]) -> None:
        """Fill the list; when `chosen` has left it, the next note takes its place."""
        place = self.list.currentIndex()
        include_resolved = self.finished.isChecked()
        resolved = self._resolved()
        self.notes = [note for note in self.every if include_resolved or note["status"] != "resolved"]
        self.finished.setText(f"resolved {resolved}")
        self.finished.setStyleSheet(f"color: {ACCENT if include_resolved else DIM};")
        self.finished.setVisible(not self.writing and resolved > 0)
        self.list.blockSignals(True)
        self.list.clear()
        for row in self.notes:
            where = note_location(row, self.revisions.get(row["revision"]))
            self.list.addItem(f"{where}  {row['status']}  {row['text']}")
        last = len(self.notes) - 1
        left = chosen is not None and any(row["id"] == chosen["id"] for row in self.every)
        index = next((i for i, row in enumerate(self.notes) if chosen and row["id"] == chosen["id"]),
                     min(place, last) if left and place >= 0 else last)
        self.list.setCurrentIndex(index)
        self.list.blockSignals(False)
        self.describe()

    def select_id(self, key: int) -> None:
        """Select a note by its id."""
        index = next((i for i, row in enumerate(self.notes) if row["id"] == key), -1)
        if index >= 0:
            self.list.setCurrentIndex(index)

    def describe(self) -> None:
        """Show the text, state and reply of the open note."""
        if self.writing:
            return
        note = self.note()
        self.changed.emit()
        for widget in (self.compare_button, self.original_button, self.decision):
            widget.setEnabled(bool(note))
        if not note:
            self.title.setText("All notes are resolved. M adds one." if self.every else "No notes yet. M adds one.")
            self.body.setText("")
            return
        version = self.revisions.get(note["revision"])
        waiting = version == max(self.revisions.values(), default=None)
        self.compare_button.setEnabled(not waiting)
        self.compare_button.setToolTip("No newer version to compare with yet" if waiting else
                                       "This version and the newest one side by side; press again to go back")
        self.decision.setText("reopen" if note["status"] == "resolved" else "resolve")
        if note["revision"] == self.current_revision:
            where = "original"
        else:
            where = f"written on {version_label(version)}"
        self.title.setText(f"{note['status']}  /  {where}")
        body = note["text"]
        if note.get("sketch"):
            body += f"  [drawing on F{note['sketch']['frame']}]"
        if note.get("reply"):
            body += f"\nagent > {note['reply']}"
        self.body.setText(body)

    def store_stamp(self) -> Optional[int]:
        """Return a value that changes with the stored notes."""
        try:
            return (self.viewer.session.folder / DB).stat().st_mtime_ns
        except OSError:
            return None

    def show_rows(self, notes: list, select: Optional[int] = None) -> None:
        """Keep the notes that were read and draw them."""
        waiting = sum(1 for note in notes if note.get("status") != "resolved")
        self.viewer.notes.setText(f"notes {waiting}")
        self.viewer.notes.setStyleSheet(f"color: {TEXT if waiting else '#464D50'};")
        self.current_revision = self.viewer.current and self.viewer.current["id"]
        versions = {item["id"]: index for index, item in enumerate(self.viewer.items)}
        self.update_notes(notes, versions, select)
        self.viewer.change_panel.show_answers()
        self.viewer.draw_rail()

    def sync(self) -> None:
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
        """Return the note's frame when it was written on the version on screen."""
        return note["frame"] if self.viewer.current and note["revision"] == self.viewer.current["id"] else None

    def toggle_notes(self) -> None:
        """Open or close the list of notes."""
        if name := self.viewer.panels.shown():
            self.viewer.panels.toggle(name)
            if not self.isHidden():
                return
        if not self.isHidden() and not self.writing:
            self.close_notes()
        else:
            self.show_notes()

    def show_notes(self) -> None:
        """Open the notes of the shown version."""
        if not self.viewer.meta or self.writing:
            return
        self.viewer.latest.setChecked(False)
        self.current_revision = self.viewer.current["id"]
        self.viewer.close_strips(self)
        self.open_list()

    def write_note(self) -> None:
        """Start a note on the current frame or the marked range."""
        if not self.viewer.meta or self.writing:
            return
        self.viewer.latest.setChecked(False)
        self.viewer.player.step(0)
        first = last = self.viewer.player.frame
        start, end = self.viewer.player.range
        if start is not None and end is not None:
            first, last = start, end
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

    def attach_item(self, title: str, request: str) -> None:
        """Attach a Library item to the note being written, or to a new one on this frame."""
        if not self.viewer.meta:
            self.viewer.show_message("Open a version first.")
            return
        self.viewer.panels.toggle("library")
        self.write_note()
        self.attach(title, request)

    def save_comment(self) -> None:
        """Save the written note with its drawing and attached items."""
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

    def decide(self) -> None:
        """Resolve or reopen the open note."""
        note = self.note()
        if not note:
            return
        status = "pending" if note["status"] == "resolved" else "resolved"
        request = dict(action="decision", revision=self.viewer.current["id"], id=note["id"], version=note["version"],
                       status=status)
        self.viewer.request(request, lambda result: self.show_rows(result["notes"], note["id"]))

    def open_original(self) -> None:
        """Open the version the note was written on, at its frame."""
        note = self.note()
        if not note:
            return
        index = self.viewer.version_index(note["revision"])
        if index is not None:
            self.viewer.player.pause()
            if self.viewer.comparison.followers:
                self.viewer.comparison.end()
            self.viewer.latest.setChecked(False)
            self.viewer.select(index, (note.get("sketch") or note)["seconds"])

    def compare_note(self) -> None:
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
        window.player.pause()
        if window.comparison.followers:
            window.comparison.end()
        window.select(last, note["seconds"])
        window.comparison.beside(window.items[index])

    def move_note(self, direction: int) -> None:
        """Open the next or previous note."""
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
