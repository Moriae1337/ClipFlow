"""The panels that cover the picture: made on first use, one open at a time."""

from typing import TYPE_CHECKING, Any, cast

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from clipflow.live.window.keyboard import HELP_NOTE, KEYS
from clipflow.live.window.ui.style import ACCENT_FILL, CARD, DIM, SOFT, TEXT
from clipflow.live.window.ui.widgets import Panel, label

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

UNLIT = "border-bottom: 2px solid transparent;"  # As tall as the lit icon, so the top bar never moves.
DATA = ("settings", "projects", "library")  # Panels that read their content from the session.


class PanelStack(QObject):
    """Build each panel on its first hover or open and keep it for later use."""

    def __init__(self, window: "LiveWindow") -> None:
        super().__init__(window)
        self.window = window
        self.made: dict[str, Any] = {}
        self._pending: dict[str, Any] = {}
        self._buttons = {window.buttons[name]: name for name in (*DATA, "help")}
        for button, name in self._buttons.items():
            button.installEventFilter(self)
            button.clicked.connect(lambda _=False, key=name: self.toggle(key))

    def __getitem__(self, name: str) -> Any:
        """Return a panel, building it on first use."""
        if name not in self.made:
            self.made[name] = panel = self._make(name)
            panel.wallpaper = self.window.wallpaper
            panel.closed.connect(self.window.setFocus)
            panel.closed.connect(self.mark_open)
        return self.made[name]

    def _make(self, name: str) -> Any:
        w = self.window
        if name == "projects":
            from clipflow.live.window.panels.projects import ProjectsPanel

            return ProjectsPanel(w.stage, w.session, w.background, w.project.show, w.project.delete)
        if name == "settings":
            from clipflow.live.window.panels.settings import SettingsPanel

            panel = SettingsPanel(w.stage, w.session, w.background, w.show_message, w.formats.picked)
            if w.updates is not None:
                button = QPushButton("Updates")
                button.clicked.connect(w.updates.open)
                panel.header.addWidget(button)
            return panel
        if name == "library":
            from clipflow.live.window.panels.library import LibraryPanel

            library = LibraryPanel(w.stage, w.session, w.background)
            library.moment = w.note_panel.moment
            library.attach.connect(w.note_panel.attach_item)
            return library
        if name == "help":
            return HelpPanel(w.stage, KEYS, HELP_NOTE)
        raise KeyError(name)

    def shown(self) -> str:
        """The name of the open panel, or an empty string."""
        return next((name for name, panel in self.made.items() if not panel.isHidden()), "")

    def toggle(self, name: str) -> None:
        """Open a panel instead of the one shown, or close it if it is open."""
        self._pending.pop(name, None)
        panel = self[name]
        if not panel.isHidden():
            panel.hide()
            self.window.setFocus()
            self.mark_open()
            return
        self.window.full.leave()  # Panels cover the picture in this window.
        for other in self.made.values():
            other.hide()
        self.window.player.pause()
        self.window.show_transport(False)
        panel.open()
        self.mark_open()

    def mark_open(self) -> None:
        """Light the icon of the open panel; player keys pause while a panel has the keyboard."""
        shown = self.shown()
        self.window.show_transport(not shown)
        self.window.keyboard.enable(not shown)
        for name, button in self.window.buttons.items():
            style = f"background: palette(base); border-bottom: 2px solid {ACCENT_FILL};" if name == shown else UNLIT
            if button.styleSheet() != style:
                button.setStyleSheet(style)

    def fit(self) -> None:
        """Give the open panel the size of the picture area."""
        for panel in self.made.values():
            if not panel.isHidden():
                panel.setGeometry(self.window.stage.rect())

    def eventFilter(self, watched: QObject, event: Any) -> bool:
        if event.type() == QEvent.Type.Enter and not self.window.player.playing():
            name = self._buttons[cast(QPushButton, watched)]
            if name not in self.made:
                panel = self[name]
                if name in DATA:
                    self._pending[name] = panel
                    QTimer.singleShot(0, self, lambda: self._prepare(name))
        return super().eventFilter(watched, event)

    def _prepare(self, name: str) -> None:
        """Skip a queued hover if the panel already opened or the window closed."""
        panel = self._pending.pop(name, None)
        if panel is not None:
            panel.prepare()

    def stop(self, *names: str) -> None:
        """Finish the background work of these panels."""
        for name in names:
            self._pending.pop(name, None)
            if name in self.made:
                self.made[name].stop()


class HelpPanel(Panel):
    """Keys grouped by task, as cards in two columns."""

    def __init__(self, parent: QWidget, groups: tuple, note: str) -> None:
        super().__init__("help", parent)
        self.header.addStretch(1)
        self.header.addWidget(label("F1 or Esc closes", DIM, 11))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        columns = QHBoxLayout(body)
        columns.setContentsMargins(0, 8, 0, 0)
        columns.setSpacing(12)
        sides = [QVBoxLayout(), QVBoxLayout()]
        for side in sides:
            side.setSpacing(12)
            columns.addLayout(side, 1)
        heights = [0, 0]
        for title, accent, rows in groups:
            card = QFrame()
            card.setObjectName("card")
            card.setStyleSheet(f"QFrame#card {{ background: {CARD}; border-left: 3px solid {accent}; }}"
                               f"QLabel {{ color: {SOFT}; font-size: 12px; }} QLabel#key {{ color: {TEXT}; }}")
            lines = QGridLayout(card)
            lines.setContentsMargins(14, 10, 14, 12)
            lines.setSpacing(6)
            lines.setColumnMinimumWidth(0, 128)
            lines.setColumnStretch(1, 1)
            lines.addWidget(label(title, accent, 11), 0, 0, 1, 2)
            for row, (keys, text) in enumerate(rows, 1):
                chip = QLabel(keys)
                chip.setObjectName("key")
                action = QLabel(text)
                action.setWordWrap(True)
                action.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                lines.addWidget(chip, row, 0, Qt.AlignmentFlag.AlignTop)
                lines.addWidget(action, row, 1)
            shortest = heights.index(min(heights))  # Balance the columns by row count.
            sides[shortest].addWidget(card)
            heights[shortest] += len(rows) + 2
        for side in sides:
            side.addStretch(1)
        scroll.setWidget(body)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        body.setStyleSheet("background: transparent;")
        self.layout_.addWidget(scroll, 1)
        footer = label(note, DIM, 11)
        footer.setWordWrap(True)
        self.layout_.addWidget(footer)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def open(self) -> None:
        super().open()
        self.setFocus()  # Esc reaches the panel, which has no text field to hold focus.
