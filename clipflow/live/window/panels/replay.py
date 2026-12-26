"""The replay panel (R): the agent's journaled decisions, one step at a time across versions."""

from html import escape
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from clipflow.live import activity as live_activity
from clipflow.live.reasons import steps as journal_steps
from clipflow.live.window.panels.changes_panel import AGENT
from clipflow.live.window.panels.notes import DIM, TEXT, version_label


def step_title(step: dict, number: int, total: int, version: Optional[int]) -> str:
    """The header line: position in the replay, version, stage and what the step did."""
    where = version_label(version) if version is not None else "version not published"
    if step["kind"] == "published":
        title = f"Replay {number}/{total}  \u00b7  {where}"
        return title if step.get("outcome") == "described" else f"{title}  \u00b7  published, not described"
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
        """Fill the panel; `seconds` are the step's times on its version, shown as links."""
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


class Replay:
    """Walk the window through the agent's journaled steps, opening each step's version at its named time."""

    def __init__(self, window):
        self.window, self.panel = window, ReplayPanel()
        self.steps: list[dict] = []
        self.index = 0
        self.panel.moved.connect(self.move)
        self.panel.picked.connect(self.go_to_time)
        self.panel.dismissed.connect(self.toggle)

    def toggle(self):
        """Open the agent's journaled steps at the first one on the shown version and go to it, or close them."""
        if not self.panel.isHidden():
            self.panel.hide()
            self.window.setFocus()
            return
        if self.window.session is None or not self.window.close_strips(self.panel):
            return
        folder, viewed = self.window.session.folder, self.window.session.viewed
        self.panel.show()
        self.window.run_job("replay", lambda: journal_steps(folder, viewed), self._loaded)

    def _loaded(self, found: list):
        if self.panel.isHidden():
            return
        self.steps = found
        here = self.window.current and live_activity.revision_key(self.window.current["path"])
        self.index = next((i for i, step in enumerate(found) if step["version"] == here), 0)
        self._show(jump=True)

    def move(self, direction: int):
        if not self.steps:
            return
        target = max(0, min(len(self.steps) - 1, self.index + direction))
        if target != self.index:
            self.index = target
            self._show(jump=True)

    def _seconds(self, step: dict) -> list[float]:
        """The step's named times, then its critique frames at this player's frame rate."""
        fps = (self.window.meta or {}).get("fps") or 0
        frames = [frame / fps for frame in step.get("frames", [])] if fps else []
        return step["seconds"] + [t for t in frames if t not in step["seconds"]]

    def _show(self, jump: bool):
        if not self.steps:
            self.panel.show_step(None, 0, 0, None, [])
            return
        step = self.steps[self.index]
        version = self.window.version_keys().get(step["version"])
        seconds = self._seconds(step)
        self.panel.show_step(step, self.index + 1, len(self.steps), version, seconds)
        if jump and version is not None:
            self.go(version, seconds[0] if seconds else None)

    def go(self, version: int, seconds: Optional[float]):
        self.window.player.media.pause()
        # Checking "latest" would open the newest version itself, before the step's time is known.
        self.window.latest.blockSignals(True)
        self.window.latest.setChecked(version == len(self.window.items) - 1)
        self.window.latest.blockSignals(False)
        self.window.select(version, seconds)

    def go_to_time(self, seconds: float):
        if self.steps:
            version = self.window.version_keys().get(self.steps[self.index]["version"])
            if version is not None:
                self.go(version, seconds)
