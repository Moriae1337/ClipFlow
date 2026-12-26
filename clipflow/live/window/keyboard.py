"""What each key does in the ClipFlow Live window."""

from typing import Callable

from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton, QSlider

from clipflow.live.window.shortcuts import SHIFT_SHARE, SHORTCUTS


class Keyboard:
    """Send the window's keys to its parts.

    Attributes:
        shortcuts: Bound shortcuts, and whether each one also works while a panel is open.
    """

    def __init__(self, window):
        self.window = window
        self.shortcuts: list[tuple[QShortcut, bool]] = []

    def bind(self):
        """Bind the player's shortcuts and keep buttons from taking the keyboard."""
        for key, mods, repeat, always in SHORTCUTS:
            shortcut = QShortcut(QKeySequence(QKeyCombination(mods, key)), self.window)
            shortcut.setAutoRepeat(repeat)
            shortcut.activated.connect(lambda k=key, m=mods: self.handle_key(k, m))
            self.shortcuts.append((shortcut, always))
        kinds = (QPushButton, QCheckBox, QComboBox, QSlider)
        for widget in [found for kind in kinds for found in self.window.findChildren(kind)]:
            if not any(panel.isAncestorOf(widget) for panel in self.window.panels.values()):
                widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Keys stay with the player.

    def enable(self, player_keys: bool):
        """Turn the player's keys on or off; shortcuts that open panels always work."""
        for shortcut, always in self.shortcuts:
            shortcut.setEnabled(always or player_keys)

    def handle_key(self, key: int, mods, repeat: bool = False) -> bool:
        """Act on one key press; `False` leaves it to the focused widget.

        Args:
            repeat: The key is held down; toggles ignore repeats.
        """
        window = self.window
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        free = all(panel.isHidden() for panel in window.panels.values())
        shortcuts: dict[int, str] = {Qt.Key.Key_P: "projects", Qt.Key.Key_Comma: "settings", Qt.Key.Key_L: "library"}
        if ctrl and key in shortcuts:
            window.toggle_panel(shortcuts[key])
        elif ctrl and key == Qt.Key.Key_T:
            window.toggle_on_top()
        elif key == Qt.Key.Key_F1 or (key in (Qt.Key.Key_H, Qt.Key.Key_Question) and not window.note_panel.writing
                                      and (free or not window.help.isHidden())):
            if not repeat:
                window.toggle_help()
        elif not free:
            return False  # Panels own the keyboard while open.
        elif key == Qt.Key.Key_Escape:
            self._escape()
        elif window.note_panel.writing:
            return False  # The comment box owns the keyboard.
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            pass  # Never click a focused button by accident.
        else:
            shift, alt = bool(mods & Qt.KeyboardModifier.ShiftModifier), bool(mods & Qt.KeyboardModifier.AltModifier)
            return (self._player_key(key, ctrl, shift, alt, repeat)
                    or bool(window.meta) and self._version_key(key, ctrl, shift, alt, repeat))
        return True

    def _escape(self):
        """Leave full screen, close the topmost open strip, or drop the range when neither is open."""
        window = self.window
        if window.full.active:
            window.full.leave()
        elif not window.note_panel.isHidden():
            window.comments.close_notes()
        elif not window.change_panel.isHidden():
            window.changes.toggle()
        elif not window.replay.panel.isHidden():
            window.replay.toggle()
        else:
            window.player.clear_range()

    def _player_key(self, key: int, ctrl: bool, shift: bool, alt: bool, repeat: bool) -> bool:
        """Act on keys that work before a version has finished opening."""
        window = self.window
        once: dict[int, Callable] = {}  # A held key counts once.
        if not ctrl:
            once = {Qt.Key.Key_C: window.comparison.add if shift else window.comparison.toggle,
                    Qt.Key.Key_W: window.comparison.toggle_wipe,
                    Qt.Key.Key_F: window.full.toggle, Qt.Key.Key_F11: window.full.toggle}
            if not alt:
                once[Qt.Key.Key_K] = window.switch_cut_mode if shift else window.cuts_button.click
        once[Qt.Key.Key_D] = window.changes.toggle
        replaying = not window.replay.panel.isHidden() and not (ctrl or alt or shift)
        if replaying and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if not repeat:
                window.replay.move(-1 if key == Qt.Key.Key_Left else 1)
        elif ctrl and key == Qt.Key.Key_O:
            window.files.choose()
        elif ctrl and key == Qt.Key.Key_S:
            if not repeat:
                window.files.save()
        elif key in once:
            if not repeat:
                once[key]()
        elif key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4):
            if window.comparison.followers:
                window.comparison.focus(key - Qt.Key.Key_1)
        elif key == Qt.Key.Key_Space:
            window.player.toggle_play()
        elif key == Qt.Key.Key_Home:
            window.player.restart_play()
        elif key in (Qt.Key.Key_Less, Qt.Key.Key_Greater):
            window.speed.step(-1 if key == Qt.Key.Key_Less else 1)
        else:
            return False
        return True

    def _version_key(self, key: int, ctrl: bool, shift: bool, alt: bool, repeat: bool) -> bool:
        """Act on keys that need the frames of the version on screen."""
        window = self.window
        player = window.player
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            direction = -1 if key == Qt.Key.Key_Left else 1
            if alt:
                player.jump_cut(direction)
            elif ctrl:
                target = player.frame_at(player.frame_times()[player.frame] + direction)
                player.step(target - player.frame)
            else:
                # Shift moves a share of the clip, so long and short clips both cross in twenty presses.
                share = max(1, round(len(player.frame_times()) * SHIFT_SHARE)) if shift else 1
                player.step(direction * share)
        elif key == Qt.Key.Key_End:
            player.step(len(player.frame_times()) - 1 - player.frame)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            window.comments.move_note(-1 if key == Qt.Key.Key_Up else 1)
        elif key == Qt.Key.Key_M:
            window.comments.write_note()
        elif key == Qt.Key.Key_N:
            window.comments.toggle_notes()
        elif key == Qt.Key.Key_R and not ctrl:
            if not repeat:
                window.replay.toggle()
        elif key == Qt.Key.Key_L:
            player.toggle_loop()
        elif key == Qt.Key.Key_BracketLeft:
            player.set_range(0)
        elif key == Qt.Key.Key_BracketRight:
            player.set_range(1)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            window.view.set_zoom(window.view.zoom * 1.25)
        elif key in (Qt.Key.Key_Minus, Qt.Key.Key_Underscore):
            window.view.set_zoom(max(1.0, window.view.zoom / 1.25))
        elif key == Qt.Key.Key_0:
            window.view.reset_zoom()
        elif key in (Qt.Key.Key_PageUp, Qt.Key.Key_PageDown):
            window.step_version(-1 if key == Qt.Key.Key_PageUp else 1)
        else:
            return False
        return True
