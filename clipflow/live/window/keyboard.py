"""Keyboard shortcuts of ClipFlow Live and their layout-independent keys."""

import sys
from typing import Callable, Optional

from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton, QSlider

from clipflow.live.window.widgets import AMBER, BLUE, GREEN

_SHIFT, _CTRL = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier
_PLAIN = Qt.KeyboardModifier.NoModifier
# Letter, digit and punctuation keys go through QShortcut: Qt's shortcut map also matches them by the
# key's place on the keyboard (the system's own ASCII layout on macOS, the virtual key on Windows, the
# Latin group on Linux), so they work on Ukrainian, Greek, Hebrew, AZERTY or any other layout.
# (key, modifiers, auto-repeat, works while a panel is open)
SHORTCUTS = (
    *((key, _CTRL, False, True) for key in (Qt.Key.Key_P, Qt.Key.Key_Comma, Qt.Key.Key_L, Qt.Key.Key_T)),
    *((key, _PLAIN, False, True) for key in (Qt.Key.Key_H, Qt.Key.Key_Question)),
    *((key, _CTRL, False, False) for key in (Qt.Key.Key_O, Qt.Key.Key_S)),
    *((key, _SHIFT, False, False) for key in (Qt.Key.Key_C, Qt.Key.Key_K)),
    *((key, _PLAIN, True, False) for key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus)),
    *((key, _PLAIN, False, False) for key in (
        Qt.Key.Key_C, Qt.Key.Key_W, Qt.Key.Key_M, Qt.Key.Key_N, Qt.Key.Key_D, Qt.Key.Key_R,
        Qt.Key.Key_K, Qt.Key.Key_F, Qt.Key.Key_L, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight,
        Qt.Key.Key_0, Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4, Qt.Key.Key_Less, Qt.Key.Key_Greater,
    )),
)
SHIFT_SHARE = 0.05  # Shift+Left/Right step, as a share of the clip length.
KEYS = (
    ("PLAYBACK", GREEN, (
        ("Space", "play / pause"),
        ("Home  End", "first / last frame"),
        ("<-  ->", "one frame"),
        ("Shift + <-  ->", "5% of the clip"),
        ("Ctrl + <-  ->", "one second"),
        ("Alt + <-  ->", "previous / next cut"),
        ("K", "show / hide cut markers"),
        ("Shift + K", "all cuts / exact cuts only"),
        ("Shift + ,", "comma (<) slows playback down to 0.25x"),
        ("Shift + .", "period (>) speeds playback up to 2x"),
        ("Wheel  + -", "zoom at the cursor; drag to look around"),
        ("0", "fit the picture to the window"),
    )),
    ("NOTES", BLUE, (
        ("M", "comment on this frame or the [ ] range; draw on the picture"),
        ("[  ]", "set In / Out, also for a sound or shot in the library"),
        ("L", "loop the range"),
        ("Esc", "leave full screen, close a strip or clear the range"),
        ("N", "list notes: compare, open original, resolve"),
        ("Up  Down", "previous / next note"),
    )),
    ("VERSIONS", AMBER, (
        ("Tab", "next version at the same moment, round"),
        ("Shift + Tab", "previous version, round"),
        ("PgUp  PgDn", "previous / next version"),
        ("Ctrl + O", "open a video as a new V00, or drop a file"),
        ("Ctrl + S", "save the version on screen"),
    )),
    ("COMPARE", BLUE, (
        ("C", "compare with the previous version, side by side"),
        ("Shift + C", "add one more version, up to four"),
        ("W", "wipe: one picture split by a line you drag"),
        ("1 - 4  click", "focus a picture: its sound, Tab and notes"),
        ("click V..", "pick, add or close a version"),
        ("D", "changes in each version, and the agent's actions"),
    )),
    ("WINDOWS", "#C9A0FF", (
        ("F  F11", "full screen, also by a double-click; F or Esc leaves"),
        ("Ctrl + P", "projects: all your edits"),
        ("Up  Down  Enter", "in projects: choose / open; Esc closes"),
        ("Ctrl + ,", "settings: folders, models, tools"),
        ("Ctrl + L", "library: this edit's shots, effects, sounds"),
        ("Ctrl + T", "keep the player on top"),
        ("F1  ?", "this help"),
    )),
    ("AGENT", AMBER, (
        ("R", "replay the agent's decisions across versions"),
        ("←  →", "while replaying: previous / next decision"),
    )),
)
HELP_NOTE = ("Notes stay on this computer. The agent reads them at its next review and may reply. "
             "Only you resolve a note.")


_latin_layouts: dict[str, Optional[int]] = {}


def _typed(vk: int, scan: int, shift: bool, hkl: int) -> str:
    """The text Windows layout `hkl` types for a key, without touching the keyboard's dead-key state."""
    import ctypes

    if sys.platform != "win32":
        return ""
    user = ctypes.windll.user32
    user.ToUnicodeEx.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int,
                                 ctypes.c_uint, ctypes.c_void_p]
    state = (ctypes.c_ubyte * 256)()
    if shift:
        state[0x10] = 0x80  # VK_SHIFT
    text = ctypes.create_unicode_buffer(4)
    return text.value[:1] if user.ToUnicodeEx(vk, scan, state, text, 4, 4, hkl) == 1 else ""


def _latin_layout() -> Optional[int]:
    """The first installed Windows keyboard layout whose A key types "a", or None."""
    if sys.platform == "win32" and "hkl" not in _latin_layouts:
        import ctypes

        user = ctypes.windll.user32
        count = user.GetKeyboardLayoutList(0, None)
        layouts = (ctypes.c_void_p * count)()
        user.GetKeyboardLayoutList(count, layouts)
        _latin_layouts["hkl"] = next((hkl for hkl in layouts if _typed(0x41, 0x1E, False, hkl) == "a"), None)
    return _latin_layouts.get("hkl")


def latin_key(event) -> Optional[int]:
    """On Windows, the key this physical key gives in the user's Latin layout, or None.

    Qt's shortcuts already find letters and digits on any layout; this covers punctuation such as
    [ ] and the comma, whose keys type letters on Cyrillic and other layouts. Windows itself does the
    lookup in a layout the user has installed, so no layout is hard-coded here.
    """
    if sys.platform != "win32" or not event.nativeVirtualKey():
        return None
    hkl = _latin_layout()
    if hkl is None:
        return None
    shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
    char = _typed(event.nativeVirtualKey(), event.nativeScanCode(), shift, hkl)
    if not (" " < char < "\x7f"):
        return None
    sequence = QKeySequence(char)
    return sequence[0].key() if sequence.count() else None  # type: ignore[index]  # Missing from the Qt hints.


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
            window.note_panel.close_notes()
        elif not window.change_panel.isHidden():
            window.change_panel.toggle()
        elif not window.replay.isHidden():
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
        once[Qt.Key.Key_D] = window.change_panel.toggle
        replaying = not window.replay.isHidden() and not (ctrl or alt or shift)
        if replaying and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if not repeat:
                window.replay.advance(-1 if key == Qt.Key.Key_Left else 1)
        elif ctrl and key == Qt.Key.Key_O:
            window.choose_video()
        elif ctrl and key == Qt.Key.Key_S:
            if not repeat:
                window.save_video()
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
            window.note_panel.move_note(-1 if key == Qt.Key.Key_Up else 1)
        elif key == Qt.Key.Key_M:
            window.note_panel.write_note()
        elif key == Qt.Key.Key_N:
            window.note_panel.toggle_notes()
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
