"""Controls around the picture: version list, speed, format and the agent line."""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import (
    QPoint,
    Qt,
    Signal,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QWidget,
)

from clipflow.live.edits import edit_format
from clipflow.live.session import ReviewSession
from clipflow.live.window.ui.style import ACCENT, AMBER, DIM, MENU, TEXT

if TYPE_CHECKING:

    from clipflow.live.window.main import LiveWindow


class UpwardComboBox(QComboBox):
    """A combo box whose list always opens above it; the player's bar sits at the window bottom."""

    def showPopup(self) -> None:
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


SPEEDS = (0.25, 0.5, 1.0, 1.5, 2.0)


class SpeedButton(QPushButton):
    """Show the viewing speed and change it by menu or step; amber while it is not 1x. Never saved.

    Attributes:
        rate: The chosen speed, one of `SPEEDS`.
    """

    changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setToolTip("Shift + comma (,) to slow down\nShift + period (.) to speed up\n"
                        "The video file does not change.")
        self.setFixedWidth(54)
        self.clicked.connect(self.open_menu)
        self.choose(1.0)

    def choose(self, rate: float) -> None:
        """Play at another speed."""
        self.rate = rate
        self.setText(f"{rate:g}x")
        self.setStyleSheet(f"color: {TEXT if rate == 1 else AMBER};")
        self.changed.emit(rate)

    def step(self, delta: int) -> None:
        """Go to the next slower (-1) or faster (1) speed; the ends stay where they are."""
        self.choose(SPEEDS[max(0, min(len(SPEEDS) - 1, SPEEDS.index(self.rate) + delta))])

    def options(self) -> QMenu:
        """Return the speeds to offer."""
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setStyleSheet(MENU)
        for rate in reversed(SPEEDS):
            action = menu.addAction(f"{rate:g}x")
            action.setCheckable(True)
            action.setChecked(rate == self.rate)
            action.triggered.connect(lambda _=False, rate=rate: self.choose(rate))
        return menu

    def open_menu(self) -> None:
        """List the speeds."""
        menu = self.options()
        menu.popup(self.mapToGlobal(QPoint(0, -menu.sizeHint().height())))


class AgentLine(QWidget):
    """Say which edit the agent works in. `go` asks to show that edit, `stay` to bring the agent to the one shown."""

    go = Signal()
    stay = Signal()

    def __init__(self) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 6, 12, 0)
        self.label = QLabel()
        self.label.setStyleSheet(f"color: {AMBER};")
        self.button = QPushButton("go to the agent")
        self.button.setStyleSheet(f"color: {ACCENT};")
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
        """Return the shown words."""
        return self.label.text()

    def follow(self, session: ReviewSession) -> None:
        """Read the agent's title and phrase again. Cheap enough to poll."""
        away = session.agent_elsewhere()
        try:
            job = json.loads((Path(away or session.folder) / ".session.json").read_text(encoding="utf8"))
            status = str(job.get("message") or "")
            # The agent's phrase takes the visible place; the current task stays in the tooltip.
            line = f"{job.get('title', 'Live')} / {job.get('phrase') or status}".rstrip(" /")
        except (OSError, ValueError, AttributeError):
            line, status = "Live", ""
        self.setToolTip(status)
        self.button.setVisible(away is not None)
        self.here.setVisible(away is not None and session.viewed is not None)
        line = f"> You are viewing {session.title()}. The agent works in {line}" if away else f"> {line}"
        if self.label.text() != line:
            self.label.setText(line)


class FormatPicker:
    """Show the format of the version on screen and the one picked for the next.

    Attributes:
        wanted: The picked `size` and `fps`, each None when the version on screen already has it.
    """

    def __init__(self, window: "LiveWindow", button: QPushButton) -> None:
        self.window, self.button = window, button
        self.wanted: dict[str, Any] = dict(size=None, fps=None)

    def show(self, wanted: dict) -> None:
        """Show the current format and the one picked for the next version."""
        assert self.window.meta is not None
        self.wanted = wanted
        size, rate = edit_format.text(self.window.meta["size"]), f"{self.window.meta['fps']:g}"
        if wanted["size"]:
            size += f" \u2192 {edit_format.text(wanted['size'])}"
        if wanted["fps"]:
            rate += f" \u2192 {wanted['fps']}"
        self.button.setText(f"{size} {rate}fps")
        self.button.setStyleSheet(f"color: {AMBER if any(wanted.values()) else DIM};")
        self.button.show()

    def menu(self) -> QMenu:
        """List sizes of the same shape, the shapes that need new framing and frame rates."""
        assert self.window.meta is not None
        menu = QMenu(self.window)
        menu.setStyleSheet(MENU)
        same, others = edit_format.offers(self.window.meta["size"])
        now = self.wanted["fps"] or round(self.window.meta["fps"])
        groups = (
            ("Next version", "size", [(size, f"{edit_format.text(size)}  {name}") for size, name in same]),
            ("Reframe every shot", "size", [(size, f"{edit_format.text(size)}  {name}") for size, name in others]),
            ("Frames per second", "fps", [(rate, f"{rate} fps") for rate in sorted({*edit_format.RATES, now})]),
        )
        marked = dict(size=self.wanted["size"] or self.window.meta["size"], fps=now)
        for title, key, rows in groups:
            menu.addSeparator()
            menu.addAction(title).setEnabled(False)  # The style draws section titles as plain lines.
            for value, name in rows:
                action = menu.addAction(name)
                action.setCheckable(True)
                action.setChecked(value == marked[key])
                action.triggered.connect(lambda _=False, key=key, value=value: self.pick(**{key: value}))
        return menu

    def offer(self) -> None:
        """Open the menu above the button."""
        if self.window.meta:
            menu = self.menu()
            menu.exec(self.button.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def pick(self, **picked) -> None:
        """Ask for the next version in another `size` or `fps`. Versions that exist stay as they are."""
        self.window.request(dict(action="format", **picked), self.picked)

    def picked(self, result: dict) -> None:
        """Show a format picked for the next version."""
        if self.window.meta:
            self.show(result["wanted"])
        size, rate = result["wanted"]["size"], result["wanted"]["fps"]
        words = " ".join(part for part in (edit_format.text(size) if size else "", f"{rate}fps" if rate else "") if part)
        if not words:
            text = "The edit keeps its format."
        elif result["reframe"]:
            text = f"The agent has a note to reframe every shot for {words}."
        else:
            text = f"The next version will be {words}."
        if words and not result["working"]:
            text += " Ask the agent to continue."
        self.window.show_message(text)
        self.window.project.refresh()
