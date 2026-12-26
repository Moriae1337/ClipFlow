"""Full screen for ClipFlow Live: only the picture, with the controls on demand."""

from typing import Optional

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

IDLE_MS, POLL_MS = 2000, 100


class Cover(QWidget):
    """The window that fills the screen; keys and dropped files go on to the player's window."""

    def __init__(self, full: "FullScreen"):
        super().__init__(full.window, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.full = full
        self.setObjectName("root")  # The background of the player's window.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dragEnterEvent = full.window.dragEnterEvent  # type: ignore[method-assign]
        self.dropEvent = full.window.dropEvent  # type: ignore[method-assign]
        self.keyPressEvent = full.window.keyPressEvent  # type: ignore[method-assign]

    def event(self, event):
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            return self.full.window.event(event)
        return super().event(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.full.place()

    def closeEvent(self, event):
        self.full.leave()


class FullScreen(QObject):
    """Show the picture in a window of its own until the user leaves, or opens a panel or a strip.

    The player's window stays as it is underneath: taking a maximized window in and out of full screen makes
    the system pass through several wrong sizes, and each one is painted.

    Attributes:
        cover: The full-screen window, or `None` outside full screen.
    """

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.cover: Optional[Cover] = None
        self.message = QLabel()
        self.blank = False  # The pointer is hidden.
        self.last = QCursor.pos()
        self.place_holder = QWidget()  # Keeps the room of the picture in the player's window.
        self.strips = (window.note_panel, window.change_panel, window.replay.panel)
        for widget in self.strips:
            widget.installEventFilter(self)
        # Asking for the pointer's place works over every widget, also those that do not track the mouse.
        self.poll = QTimer(self)
        self.poll.setInterval(POLL_MS)
        self.poll.timeout.connect(self._look)
        self.idle = QTimer(self)
        self.idle.setInterval(IDLE_MS)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self._rest)
        self.fade = QTimer(self)
        self.fade.setInterval(IDLE_MS)
        self.fade.setSingleShot(True)
        self.fade.timeout.connect(lambda: self.message.hide())

    @property
    def active(self) -> bool:
        return self.cover is not None

    def toggle(self):
        if self.active:
            self.leave()
        else:
            self.enter()

    def enter(self):
        window = self.window
        if window.note_panel.writing:  # Its box has no place in full screen, and closing it would lose the text.
            window.show_message("Save or cancel the note first.")
            return
        for strip, close in zip(self.strips, (window.comments.close_notes, window.changes.toggle, window.replay.toggle)):
            if not strip.isHidden():
                close()
        self.cover = Cover(self)
        self.message = QLabel(self.cover)  # The status line is out of sight, so its messages go over the picture.
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setStyleSheet("background: #0B0D0E; color: #D9DEDF; padding: 6px 10px;")
        self.message.hide()
        self.cover.setGeometry(window.screen().geometry())
        window.layout().replaceWidget(window.stage, self.place_holder)
        self.place_holder.show()
        layout = QVBoxLayout(self.cover)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(window.stage)
        window.layout().removeWidget(window.transport)
        window.transport.setParent(self.cover)  # Lies over the picture, hidden until the pointer comes near.
        window.transport.hide()
        window.stage.show()
        window.full_button.setToolTip("Leave full screen (F or Esc)")
        self._share_keys(True)
        self.cover.showFullScreen()
        self.cover.activateWindow()
        self.cover.setFocus()
        self.last = QCursor.pos()
        self.poll.start()
        self.idle.start()
        self.say("F or Esc leaves full screen")

    def leave(self):
        if self.cover is None:
            return
        window, cover, self.cover = self.window, self.cover, None
        for timer in (self.poll, self.idle, self.fade):
            timer.stop()
        self._point(True)
        self._share_keys(False)
        window.full_button.setToolTip("Full screen (F)")
        window.layout().replaceWidget(self.place_holder, window.stage)
        self.place_holder.hide()
        window.stage.show()
        window.layout().addWidget(window.transport)
        window.transport.show()
        window.mark_open()
        window.layout().activate()
        window.repaint()  # Whole again before the full-screen window goes away.
        window.activateWindow()
        window.setFocus()
        cover.hide()
        cover.deleteLater()

    def _share_keys(self, everywhere: bool):
        """Let the player's shortcuts work in the full-screen window too."""
        for shortcut, _ in self.window.keyboard.shortcuts:
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut if everywhere else Qt.ShortcutContext.WindowShortcut)

    def say(self, text: str):
        """Show a short message over the picture; does nothing outside full screen."""
        if self.cover and text:
            self.message.setText(text)
            self.message.adjustSize()
            self.message.move((self.cover.width() - self.message.width()) // 2, 16)  # Clear of the version tags.
            self.message.show()
            self.message.raise_()
            self.fade.start()

    def place(self):
        """Keep the controls at the bottom edge, as tall as they need."""
        if self.cover:
            bar = self.window.transport
            tall = bar.sizeHint().height()
            bar.setGeometry(0, self.cover.height() - tall, self.cover.width(), tall)

    def show_bar(self):
        self.place()
        self.window.transport.show()
        self.window.transport.raise_()
        self.idle.start()

    def eventFilter(self, watched, event):
        if self.active and event.type() == QEvent.Type.Show:
            self.leave()  # A strip needs the player's window.
        return False

    def _look(self):
        """Wake the pointer when it moved, and the controls when it is near them."""
        place = QCursor.pos()
        if self.cover is None or place == self.last:
            return
        self.last = place
        self._point(True)
        self.idle.start()
        if self.cover.mapFromGlobal(place).y() >= self.cover.height() - self.window.transport.sizeHint().height() - 40:
            self.show_bar()

    def _rest(self):
        """Hide the pointer and the controls, unless they are in use."""
        if self.cover is None:
            return
        bar = self.window.transport
        used = (QApplication.activePopupWidget() or QApplication.mouseButtons() != Qt.MouseButton.NoButton
                or not bar.isHidden() and bar.rect().contains(bar.mapFromGlobal(QCursor.pos())))
        if used or not self.cover.isActiveWindow():
            self.idle.start()
            return
        bar.hide()
        self._point(False)

    def _point(self, shown: bool):
        if shown == self.blank:
            self.blank = not shown
            if shown:
                QApplication.restoreOverrideCursor()
            else:
                QApplication.setOverrideCursor(Qt.CursorShape.BlankCursor)
