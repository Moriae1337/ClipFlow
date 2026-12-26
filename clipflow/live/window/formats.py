"""The size and frame rate button under the picture."""

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QMenu

from clipflow.live import edit_format
from clipflow.live.window.widgets import AMBER, DIM, MENU


class FormatPicker:
    """Show the version's format and ask for another one in the next version.

    Attributes:
        wanted: A picked `size` and `fps` that no version has yet.
    """

    def __init__(self, window):
        self.window = window
        self.clear()

    def clear(self):
        self.wanted = dict(size=None, fps=None)

    def show(self):
        size, rate = edit_format.text(self.window.meta["size"]), f"{self.window.meta['fps']:g}"
        if self.wanted["size"]:
            size += f" \u2192 {edit_format.text(self.wanted['size'])}"
        if self.wanted["fps"]:
            rate += f" \u2192 {self.wanted['fps']}"
        self.window.format.setText(f"{size} {rate}fps")
        self.window.format.setStyleSheet(f"color: {AMBER if any(self.wanted.values()) else DIM};")
        self.window.format.show()

    def menu(self) -> QMenu:
        """List sizes of the same shape, the shapes that need new framing and frame rates."""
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
            menu.exec(self.window.format.mapToGlobal(QPoint(0, -menu.sizeHint().height())))

    def pick(self, **picked):
        """Ask for the next version in another `size` or `fps`. Versions that exist stay as they are."""
        request = dict(action="format", **picked)
        self.window.background.call("format", lambda: self.window.session.execute(request), self.picked,
                                    self.window.show_message)

    def picked(self, result: dict):
        """Show a format picked for the next version."""
        self.wanted = result["wanted"]
        if self.window.meta:
            self.show()
        size, rate = self.wanted["size"], self.wanted["fps"]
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
