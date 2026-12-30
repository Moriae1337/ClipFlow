"""The panels that cover the picture: made on first use, one open at a time."""

from typing import Any

from PySide6.QtCore import QEvent, QObject, QTimer

from clipflow.live.window.keyboard import HELP_NOTE, KEYS
from clipflow.live.window.style import ACCENT_FILL

UNLIT = "border-bottom: 2px solid transparent;"  # As tall as the lit icon, so the top bar never moves.
DATA = ("settings", "projects", "library")  # Panels that read their content from the session.


class PanelStack(QObject):
    """Build each panel on its first hover or open and keep it for later use."""

    def __init__(self, window):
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
            from clipflow.live.window.panels.projects_panel import ProjectsPanel

            return ProjectsPanel(w.stage, w.session, w.background, w.show_project, w.delete_current)
        if name == "settings":
            from clipflow.live.window.panels.settings_panel import SettingsPanel

            panel = SettingsPanel(w.stage, w.session, w.background, w.show_message, w.formats.picked)
            if w.updates is not None:
                from PySide6.QtWidgets import QPushButton

                button = QPushButton("Updates")
                button.clicked.connect(w.updates.open)
                panel.header.addWidget(button)
            return panel
        if name == "library":
            from clipflow.live.window.panels.library_panel import LibraryPanel

            library = LibraryPanel(w.stage, w.session, w.background)
            library.revision = lambda: w.current and w.current["id"]
            library.moment = w.note_panel.moment
            library.attach.connect(w.note_panel.attach_item)
            return library
        if name == "help":
            from clipflow.live.window.panels.help_panel import HelpPanel

            return HelpPanel(w.stage, KEYS, HELP_NOTE)
        raise KeyError(name)

    def shown(self) -> str:
        """The name of the open panel, or an empty string."""
        return next((name for name, panel in self.made.items() if not panel.isHidden()), "")

    def toggle(self, name: str):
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
        self.window.player.media.pause()
        self.window.show_transport(False)
        panel.open()
        self.mark_open()

    def mark_open(self):
        """Light the icon of the open panel; player keys pause while a panel has the keyboard."""
        shown = self.shown()
        self.window.show_transport(not shown)
        self.window.keyboard.enable(not shown)
        for name, button in self.window.buttons.items():
            style = f"background: palette(base); border-bottom: 2px solid {ACCENT_FILL};" if name == shown else UNLIT
            if button.styleSheet() != style:
                button.setStyleSheet(style)

    def fit(self):
        """Give the open panel the size of the picture area."""
        for panel in self.made.values():
            if not panel.isHidden():
                panel.setGeometry(self.window.stage.rect())

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Enter and not self.window.player.playing():
            name = self._buttons[watched]
            if name not in self.made:
                panel = self[name]
                if name in DATA:
                    self._pending[name] = panel
                    QTimer.singleShot(0, self, lambda: self._prepare(name))
        return super().eventFilter(watched, event)

    def _prepare(self, name: str):
        """Skip a queued hover if the panel already opened or the window closed."""
        panel = self._pending.pop(name, None)
        if panel is not None:
            panel.prepare()

    def stop(self, *names: str):
        """Finish the background work of these panels."""
        for name in names:
            self._pending.pop(name, None)
            if name in self.made:
                self.made[name].stop()
