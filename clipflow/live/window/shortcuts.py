"""Keyboard shortcuts of ClipFlow Live and their layout-independent keys."""

import sys
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence

from clipflow.live.window.widgets import AMBER, BLUE, GREEN

_SHIFT, _CTRL = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier
_PLAIN = Qt.KeyboardModifier.NoModifier
# Letter, digit and punctuation keys go through QShortcut: Qt's shortcut map also matches them by the
# key's place on the keyboard (the system's own ASCII layout on macOS, the virtual key on Windows, the
# Latin group on Linux), so they work on Ukrainian, Greek, Hebrew, AZERTY or any other layout.
# (key, modifiers, auto-repeat, works while a panel is open)
SHORTCUTS = (
    (Qt.Key.Key_P, _CTRL, False, True), (Qt.Key.Key_Comma, _CTRL, False, True),
    (Qt.Key.Key_L, _CTRL, False, True), (Qt.Key.Key_T, _CTRL, False, True),
    (Qt.Key.Key_H, _PLAIN, False, True), (Qt.Key.Key_Question, _PLAIN, False, True),
    (Qt.Key.Key_O, _CTRL, False, False), (Qt.Key.Key_S, _CTRL, False, False),
    (Qt.Key.Key_C, _PLAIN, False, False),
    (Qt.Key.Key_C, _SHIFT, False, False), (Qt.Key.Key_W, _PLAIN, False, False),
    (Qt.Key.Key_M, _PLAIN, False, False), (Qt.Key.Key_N, _PLAIN, False, False),
    (Qt.Key.Key_D, _PLAIN, False, False), (Qt.Key.Key_R, _PLAIN, False, False),
    (Qt.Key.Key_K, _PLAIN, False, False), (Qt.Key.Key_K, _SHIFT, False, False),
    (Qt.Key.Key_F, _PLAIN, False, False),
    (Qt.Key.Key_L, _PLAIN, False, False), (Qt.Key.Key_BracketLeft, _PLAIN, False, False),
    (Qt.Key.Key_BracketRight, _PLAIN, False, False), (Qt.Key.Key_Plus, _PLAIN, True, False),
    (Qt.Key.Key_Equal, _PLAIN, True, False), (Qt.Key.Key_Minus, _PLAIN, True, False),
    (Qt.Key.Key_0, _PLAIN, False, False), (Qt.Key.Key_1, _PLAIN, False, False),
    (Qt.Key.Key_2, _PLAIN, False, False), (Qt.Key.Key_3, _PLAIN, False, False),
    (Qt.Key.Key_4, _PLAIN, False, False), (Qt.Key.Key_Less, _PLAIN, False, False),
    (Qt.Key.Key_Greater, _PLAIN, False, False),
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
