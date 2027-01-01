"""Replay the agent's descriptions and replies across published versions."""

from html import escape
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from clipflow.live.edits.versions import revision_key
from clipflow.live.review.journal import steps
from clipflow.live.window.ui.style import AGENT, DIM, TEXT
from clipflow.live.window.ui.widgets import version_label

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow


def step_title(number: int, total: int, version: Optional[int]) -> str:
    """Show the replay position and version."""
    where = version_label(version) if version is not None else "version not published"
    return f"Replay {number}/{total}  \u00b7  {where}"


def step_html(step: dict) -> str:
    """Escape the version description and comment replies for rich text."""
    lines = []
    if step.get("text"):
        lines.append(escape(step["text"]))
    lines.extend(f"&nbsp;&nbsp;&middot; {escape(note)}" for note in step.get("notes", []))
    return "<br>".join(lines)


class ReplayPanel(QFrame):
    """Show one version with links to named times and arrows to switch versions."""

    def __init__(self, viewer: "LiveWindow") -> None:
        super().__init__()
        self.viewer = viewer
        self.steps: list[dict] = []
        self.index = 0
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
        self.back.clicked.connect(lambda: self.advance(-1))
        self.forward = QPushButton("\u25b6")
        self.forward.setToolTip("Next step (\u2192)")
        self.forward.clicked.connect(lambda: self.advance(1))
        close = QPushButton("close")
        close.setToolTip("R or Esc")
        close.clicked.connect(self.toggle)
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
        self.times.linkActivated.connect(lambda link: self.go_to_time(float(link)))
        column.addWidget(self.times)
        self.hide()

    def show_step(self, step: Optional[dict], number: int, total: int, version: Optional[int],
                  seconds: list[float]) -> None:
        """Fill the panel; `seconds` are the step's times on its version, shown as links."""
        self.back.setEnabled(number > 1)
        self.forward.setEnabled(number < total)
        self.title.setText(step_title(number, total, version) if step else "No versions yet")
        body = step_html(step) if step else ""
        self.body.setText(body)
        self.body.setVisible(bool(body))
        links = "  ".join(f'<a href="{t}" style="color: {AGENT};">{t:.2f}s</a>' for t in seconds)
        self.times.setText(f"named times: {links}" if links else "")
        self.times.setVisible(bool(links))

    def toggle(self) -> None:
        """Open the replay on the current version, or close it."""
        if not self.isHidden():
            self.hide()
            self.viewer.setFocus()
            return
        if not self.viewer.close_strips(self):
            return
        folder, viewed = self.viewer.session.folder, self.viewer.session.viewed
        self.show()
        self.viewer.run_job("replay", lambda: steps(folder, viewed), self._loaded)

    def _loaded(self, found: list) -> None:
        if self.isHidden():
            return
        self.steps = found
        here = self.viewer.current and revision_key(self.viewer.current["path"])
        self.index = next((i for i, step in enumerate(found) if step["version"] == here), 0)
        self._show()

    def advance(self, direction: int) -> None:
        """Move by one step."""
        if not self.steps:
            return
        target = max(0, min(len(self.steps) - 1, self.index + direction))
        if target != self.index:
            self.index = target
            self._show()

    def _show(self) -> None:
        if not self.steps:
            self.show_step(None, 0, 0, None, [])
            return
        step = self.steps[self.index]
        version = self.viewer.version_keys().get(step["version"])
        seconds = step["seconds"]
        self.show_step(step, self.index + 1, len(self.steps), version, seconds)
        if version is not None:
            self.go(version, seconds[0] if seconds else None)

    def go(self, version: int, seconds: Optional[float]) -> None:
        """Open a version, at `seconds` when given."""
        self.viewer.player.pause()
        # Checking "latest" would open the newest version itself, before the step's time is known.
        self.viewer.latest.blockSignals(True)
        self.viewer.latest.setChecked(version == len(self.viewer.items) - 1)
        self.viewer.latest.blockSignals(False)
        self.viewer.select(version, seconds)

    def go_to_time(self, seconds: float) -> None:
        """Go to one of the step's times."""
        if self.steps:
            version = self.viewer.version_keys().get(self.steps[self.index]["version"])
            if version is not None:
                self.go(version, seconds)
