"""Full screen for ClipFlow Live: only the picture, with the controls on demand."""

from typing import TYPE_CHECKING, Any, Optional, cast

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QEvent, QObject, QPropertyAnimation, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QCursor, QResizeEvent
from PySide6.QtWidgets import QApplication, QGraphicsOpacityEffect, QLabel, QLayout, QVBoxLayout, QWidget

if TYPE_CHECKING:
    from clipflow.live.window.main import LiveWindow

IDLE_MS, POLL_MS = 2000, 100


class Cover(QWidget):
    """The window that fills the screen; keys and dropped files go on to the player's window."""

    def __init__(self, full: "FullScreen") -> None:
        super().__init__(full.window, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.full = full
        self.setObjectName("root")  # The background of the player's window.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.dragEnterEvent = full.window.dragEnterEvent  # type: ignore[method-assign]
        self.dropEvent = full.window.dropEvent  # type: ignore[method-assign]
        self.keyPressEvent = full.window.keyPressEvent  # type: ignore[method-assign]

    def event(self, event: Any) -> bool:
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            return self.full.window.event(event)
        return super().event(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.full.place()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.full.leave()


class FullScreen(QObject):
    """Show the picture in a window of its own until the user leaves, or opens a panel or a strip.

    The player's window stays as it is underneath: taking a maximized window in and out of full screen makes
    the system pass through several wrong sizes, and each one is painted.

    Attributes:
        cover: The full-screen window, or `None` outside full screen.
    """

    def __init__(self, window: "LiveWindow") -> None:
        super().__init__(window)
        self.window = window
        self.cover: Optional[Cover] = None
        self.message = QLabel()
        self.blank = False  # The pointer is hidden.
        self.last = QCursor.pos()
        self.place_holder = QWidget()  # Keeps the room of the picture in the player's window.
        self.strips = (window.note_panel, window.change_panel, window.replay)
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
        self.bar_fade = QPropertyAnimation(self)
        self.bar_fade.setPropertyName(b"opacity")
        self.bar_fade.setStartValue(0.0)
        self.bar_fade.setEndValue(1.0)
        self.bar_fade.setDuration(210)
        self.bar_fade.setEasingCurve(QEasingCurve.Type.OutQuad)
        self.bar_fade.finished.connect(self._finish_fade)

    @property
    def active(self) -> bool:
        """Whether the picture covers the screen."""
        return self.cover is not None

    def toggle(self) -> None:
        """Enter or leave full screen."""
        if self.active:
            self.leave()
        else:
            self.enter()

    def enter(self) -> None:
        """Move the picture and the playback controls into a window of the screen's size."""
        window = self.window
        if not window.close_strips():
            return
        self.cover = Cover(self)
        self.message = QLabel(self.cover)  # The status line is out of sight, so its messages go over the picture.
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setStyleSheet("background: palette(window); color: #D9DEDF; padding: 6px 10px;")
        self.message.hide()
        self.cover.setGeometry(window.screen().geometry())
        cast(QLayout, window.layout()).replaceWidget(window.stage, self.place_holder)
        self.place_holder.show()
        layout = QVBoxLayout(self.cover)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(window.stage)
        cast(QLayout, window.layout()).removeWidget(window.transport)
        window.transport.setParent(self.cover)  # Lies over the picture, hidden until the pointer comes near.
        window.transport.hide()
        opacity = QGraphicsOpacityEffect(window.transport)
        opacity.setOpacity(0.0)
        window.transport.setGraphicsEffect(opacity)
        self.bar_fade.setTargetObject(opacity)
        self._compact(True)
        window.stage.show()
        window.full_button.setToolTip("Leave full screen (F or Esc)")
        self._share_keys(True)
        self.cover.showFullScreen()
        self.cover.activateWindow()
        self.cover.setFocus()
        self.last = QCursor.pos()
        self.poll.start()
        self.idle.start()

    def leave(self) -> None:
        """Put the picture and the controls back into the player window."""
        if self.cover is None:
            return
        window, cover, self.cover = self.window, self.cover, None
        for timer in (self.poll, self.idle, self.fade):
            timer.stop()
        self._point(True)
        self._share_keys(False)
        self.bar_fade.stop()
        self.bar_fade.setTargetObject(cast(Any, None))
        window.transport.setGraphicsEffect(cast(Any, None))
        self._compact(False)
        window.full_button.setToolTip("Full screen (F)")
        cast(QLayout, window.layout()).replaceWidget(self.place_holder, window.stage)
        self.place_holder.hide()
        window.stage.show()
        cast(QLayout, window.layout()).addWidget(window.transport)
        window.transport.show()
        window.panels.mark_open()
        cast(QLayout, window.layout()).activate()
        window.repaint()  # Whole again before the full-screen window goes away.
        window.activateWindow()
        window.setFocus()
        cover.hide()
        cover.deleteLater()

    def _compact(self, compact: bool) -> None:
        """Keep the same playback controls and seek position across both layouts."""
        window = self.window
        for widget in (window.restart, window.edit_controls, window.mark):
            widget.setVisible(not compact)
        window.seek.set_compact(compact)
        window.player.show_time()
        cast(QLayout, window.transport.layout()).activate()

    def _share_keys(self, everywhere: bool) -> None:
        """Let the player's shortcuts work in the full-screen window too."""
        for shortcut, _ in self.window.keyboard.shortcuts:
            shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut if everywhere else Qt.ShortcutContext.WindowShortcut)

    def say(self, text: str) -> None:
        """Show a short message over the picture; does nothing outside full screen."""
        if self.cover and text:
            self.message.setText(text)
            self.message.adjustSize()
            self.message.move((self.cover.width() - self.message.width()) // 2, 16)  # Clear of the version tags.
            self.message.show()
            self.message.raise_()
            self.fade.start()

    def place(self) -> None:
        """Keep the controls at the bottom edge, as tall as they need."""
        if self.cover:
            bar = self.window.transport
            tall = bar.sizeHint().height()
            bar.setGeometry(0, self.cover.height() - tall, self.cover.width(), tall)

    def show_bar(self) -> None:
        """Fade the playback controls in."""
        self.place()
        bar = self.window.transport
        if bar.isHidden():
            bar.show()
            bar.raise_()
            self.bar_fade.setDirection(QAbstractAnimation.Direction.Forward)
            self.bar_fade.start()
        elif self.bar_fade.direction() == QAbstractAnimation.Direction.Backward:
            self.bar_fade.setDirection(QAbstractAnimation.Direction.Forward)
        self.idle.start()

    def _finish_fade(self) -> None:
        if self.bar_fade.direction() == QAbstractAnimation.Direction.Backward:
            self.window.transport.hide()

    def eventFilter(self, watched: QObject, event: Any) -> bool:
        if self.active and event.type() == QEvent.Type.Show:
            self.leave()  # A strip needs the player's window.
        return False

    def _look(self) -> None:
        """Wake the pointer when it moved, and the controls when it is near them."""
        place = QCursor.pos()
        if self.cover is None or place == self.last:
            return
        self.last = place
        self._point(True)
        self.idle.start()
        if self.cover.mapFromGlobal(place).y() >= self.cover.height() - self.window.transport.sizeHint().height() - 40:
            self.show_bar()

    def _rest(self) -> None:
        """Hide the pointer and the controls, unless they are in use."""
        if self.cover is None:
            return
        bar = self.window.transport
        used = (QApplication.activePopupWidget() or QApplication.mouseButtons() != Qt.MouseButton.NoButton
                or not bar.isHidden() and bar.rect().contains(bar.mapFromGlobal(QCursor.pos())))
        if used or not self.cover.isActiveWindow():
            self.idle.start()
            return
        if not bar.isHidden():
            self.bar_fade.setDirection(QAbstractAnimation.Direction.Backward)
            if self.bar_fade.state() == QAbstractAnimation.State.Stopped:
                self.bar_fade.start()
        self._point(False)

    def _point(self, shown: bool) -> None:
        if shown == self.blank:
            self.blank = not shown
            if shown:
                QApplication.restoreOverrideCursor()
            else:
                QApplication.setOverrideCursor(Qt.CursorShape.BlankCursor)
