"""The replay panel (R): the agent's journaled decisions, one step at a time across versions."""

from html import escape
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from clipflow.interfaces.commands.live_qt_changes import AGENT
from clipflow.interfaces.commands.live_qt_notes import DIM, TEXT


def step_title(step: dict, number: int, total: int, version: Optional[int]) -> str:
    """The header line: position in the replay, version, stage and what the step did."""
    where = f"V{version:02d}" if version is not None else "version not published"
    did = "made this version" if step["kind"] == "made" else f"checked ({step.get('outcome') or 'note'})"
    return f"Replay {number}/{total}  \u00b7  run {step['run']}  \u00b7  {where}  \u00b7  {step.get('stage') or ''}: {did}"


def step_html(step: dict) -> str:
    """The agent's own words for one step, escaped, with its intent, focus and critique notes."""
    lines = []
    if step.get("intent"):
        lines.append(f"<b>why:</b> {escape(step['intent'])}")
    if step.get("focus"):
        lines.append(f"<b>focus:</b> {escape(step['focus'])}")
    lines.append(escape(step.get("text") or ""))
    lines.extend(f"&nbsp;&nbsp;&middot; {escape(note)}" for note in step.get("notes", []))
    return "<br>".join(lines)


class ReplayPanel(QFrame):
    """Show one journaled step; arrows or buttons move through them and times are links."""

    moved = Signal(int)  # -1 or +1
    picked = Signal(float)  # Seconds named by the step, on its version.
    dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"ReplayPanel {{ border-left: 2px solid {AGENT}; }}")
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 4, 4, 4)
        column.setSpacing(3)
        header = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {AGENT};")
        self.title.setWordWrap(True)
        self.back = QPushButton("\u25c0")
        self.back.setToolTip("Previous step (\u2190)")
        self.back.clicked.connect(lambda: self.moved.emit(-1))
        self.forward = QPushButton("\u25b6")
        self.forward.setToolTip("Next step (\u2192)")
        self.forward.clicked.connect(lambda: self.moved.emit(1))
        close = QPushButton("close")
        close.setToolTip("R or Esc")
        close.clicked.connect(self.dismissed.emit)
        header.addWidget(self.title, 1)
        for widget in (self.back, self.forward, close):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # The player keeps the arrows.
            header.addWidget(widget)
        column.addLayout(header)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.setStyleSheet(f"color: {TEXT};")
        column.addWidget(self.body)
        self.times = QLabel()
        self.times.setTextFormat(Qt.TextFormat.RichText)
        self.times.setStyleSheet(f"color: {DIM};")
        self.times.linkActivated.connect(lambda link: self.picked.emit(float(link)))
        column.addWidget(self.times)
        self.hide()

    def show_step(self, step: Optional[dict], number: int, total: int, version: Optional[int],
                  seconds: list[float]):
        """Fill the panel; ``seconds`` are the step's times on its version, shown as links."""
        self.back.setEnabled(number > 1)
        self.forward.setEnabled(number < total)
        if step is None:
            self.title.setText("Replay: the agent has not journaled any workflow step in this project yet.")
            self.body.setText("")
            self.times.setText("")
            return
        self.title.setText(step_title(step, number, total, version))
        self.body.setText(step_html(step))
        links = "  ".join(f'<a href="{t}" style="color: {AGENT};">{t:.2f}s</a>' for t in seconds)
        self.times.setText(f"named times: {links}" if links else "no time named in this step")
