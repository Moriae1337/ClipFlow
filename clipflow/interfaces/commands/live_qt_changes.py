"""The change list (D): what differs from the previous version, computed by ClipFlow from saved plans."""

from html import escape
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from clipflow.interfaces.commands.live_qt_notes import CHANGE, DIM, STATUS_COLORS, TEXT

AGENT = "#AFA9EC"  # The agent's own words: a different colour from ClipFlow's facts.
BROAD = frozenset(("grade", "look", "sound"))  # Usually long: drawn faint on the rail.
AREA_NAMES = dict(picture="picture", shot="shot", speed="speed", effect="effect", transition="transition", title="title",
                  grade="grade", layer="layer", voice="voice", sound="sound", look="look")


def change_row(change: dict) -> str:
    """One list line: start time, area and ClipFlow's description."""
    return f"{change['start']:6.2f}s   {AREA_NAMES.get(change['area'], change['area']):<10}  {change['text']}"


def answer_row(answer: dict) -> str:
    """One list line for a user note this version answers: where, the note, the status and the reply."""
    where = f"{answer['seconds']:6.2f}s" if answer.get("seconds") is not None else "   --  "
    status = answer["status"].replace("_", " ")
    return f"{where}   \u21a9 your note  \u201c{answer['text']}\u201d  \u00b7 {status} \u2014 {answer['reply']}"


class ChangePanel(QFrame):
    """List what changed since the previous version; picking a row jumps to its start.

    User notes this version answers come first, so a viewer sees what changed because of them.
    """

    picked = Signal(float)
    dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"ChangePanel {{ border-left: 2px solid {CHANGE}; }}"
                           f" QListWidget {{ background: #15181A; border: none; color: {TEXT}; }}"
                           f" QListWidget::item:selected {{ background: #1F3A33; color: white; }}")
        self.changes: list[dict] = []
        self.answers: list[dict] = []
        self.targets: list[Optional[float]] = []  # Seconds per list row; None cannot be located here.
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        header = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {CHANGE};")
        self.title.setWordWrap(True)
        close = QPushButton("close")
        close.setToolTip("D or Esc")
        close.clicked.connect(self.dismissed.emit)
        header.addWidget(self.title, 1)
        header.addWidget(close)
        column.addLayout(header)
        self.list = QListWidget()
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # The player keeps the keyboard.
        self.list.setMaximumHeight(140)
        self.list.itemClicked.connect(self._clicked)
        column.addWidget(self.list)
        self.reasons = QLabel()
        self.reasons.setWordWrap(True)
        self.reasons.setTextFormat(Qt.TextFormat.RichText)
        self.reasons.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reasons.setStyleSheet(f"color: {AGENT}; padding-top: 4px;")
        self.reasons.hide()
        column.addWidget(self.reasons)
        self.hide()

    def show_reasons(self, items: list[dict]):
        """Show what the agent said about this version: why it made it and what it checked."""
        lines = []
        for item in items:
            stage = escape(str(item.get("stage") or ""))
            if item["kind"] == "made":
                head = f"<b>agent &rsaquo; why ({stage})</b>"
                said = escape(item["intent"]) + " &mdash; " if item.get("intent") else ""
            else:
                head = f"agent &rsaquo; checked {stage}"
                said = ""
            notes = "".join(f"<br>&nbsp;&nbsp;&middot; {escape(note)}" for note in item.get("notes", []))
            lines.append(f"{head}: {said}{escape(item.get('text') or '')}{notes}")
        self.reasons.setText("<br>".join(lines))
        self.reasons.setVisible(bool(lines))

    def show_changes(self, changes: Optional[list[dict]], version: int, previous: Optional[int],
                     method: Optional[str] = "plan"):
        """Fill the list; ``method`` says how it was found: "plan", "pictures" or None (could not compare)."""
        self.changes = changes or []
        if previous is None:
            self.title.setText(f"V{version:02d} is the first version: nothing to compare with.")
        elif changes is None:
            self.title.setText(f"V{version:02d} vs V{previous:02d}: could not compare these versions.")
        elif method == "pictures":
            # No plan was saved, so only the pictures were compared: where, not what or why; no sound.
            found = f"{len(changes)} places where the picture differs" if changes else "the pictures look the same"
            self.title.setText(f"V{version:02d} vs V{previous:02d}: {found}. Compared by picture only "
                               "(no project saved): what changed and the sound are not known.")
        elif not changes:
            self.title.setText(f"V{version:02d} vs V{previous:02d}: the plans are the same.")
        else:
            self.title.setText(f"V{version:02d} vs V{previous:02d}: {len(changes)} changes, found by ClipFlow")
        self._fill()

    def show_answers(self, answers: list[dict]):
        """List the user notes this version answers: dicts with seconds (or None), text, status and reply."""
        self.answers = answers
        self._fill()

    def _fill(self):
        self.list.clear()
        self.targets = []
        for answer in self.answers:
            item = QListWidgetItem(answer_row(answer))
            item.setForeground(QColor(STATUS_COLORS.get(answer["status"], TEXT)))
            item.setToolTip("The agent's reply to your note" if answer.get("seconds") is not None
                            else "The agent's reply to your note; the spot is not found in this version")
            self.list.addItem(item)
            self.targets.append(answer.get("seconds"))
        for change in self.changes:
            item = QListWidgetItem(change_row(change))
            item.setForeground(QColor(DIM if change["action"] == "removed" else TEXT))
            item.setToolTip(f"{change['start']:.2f}-{change['end']:.2f}s  {change['action']}")
            self.list.addItem(item)
            self.targets.append(change["start"])
        self.list.setVisible(bool(self.targets))

    def _clicked(self, item: QListWidgetItem):
        row = self.list.row(item)
        if 0 <= row < len(self.targets) and self.targets[row] is not None:
            self.picked.emit(self.targets[row])
