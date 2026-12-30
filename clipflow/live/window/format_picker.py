"""The size and frame rate under the picture, and the menu that changes them for the next version."""

from typing import Any

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QMenu, QPushButton

from clipflow.live.edits import edit_format
from clipflow.live.window.style import AMBER, DIM, MENU


class FormatPicker:
    """Show the format of the version on screen and the one picked for the next.

    Attributes:
        wanted: The picked `size` and `fps`, each None when the version on screen already has it.
    """

    def __init__(self, window, button: QPushButton):
        self.window, self.button = window, button
        self.wanted: dict[str, Any] = dict(size=None, fps=None)

    def show(self, wanted: dict):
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

    def offer(self):
        if self.window.meta:
            menu = self.menu()
            menu.exec(self.button.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def pick(self, **picked):
        """Ask for the next version in another `size` or `fps`. Versions that exist stay as they are."""
        self.window.request(dict(action="format", **picked), self.picked)

    def picked(self, result: dict):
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
        self.window.refresh()
