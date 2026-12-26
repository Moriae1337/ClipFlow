"""Type real Windows key messages into the Qt player under every installed keyboard layout.

Run by test_live_qt with CLIPFLOW_DESKTOP_TESTS=1. The layout changes for this process's thread only, and
messages go to the player's own window. Prints one line per layout; a key that did not act once is "MISS".
"""

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from clipflow.live.window.main import LiveWindow
from clipflow.live.window.shortcuts import SHORTCUTS

KEYS = {"C": 0x43, "W": 0x57, "M": 0x4D, "L": 0x4C, "[": 0xDB, "]": 0xDD, "=": 0xBB, "-": 0xBD, "0": 0x30}


def main(folder: Path) -> int:
    user = ctypes.windll.user32
    user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user.ActivateKeyboardLayout.argtypes = [ctypes.c_void_p, wintypes.UINT]
    user.ActivateKeyboardLayout.restype = ctypes.c_void_p
    app = QApplication([])
    window = LiveWindow(folder / "output/live", folder / "tmp", base=folder, poll_ms=100)
    window.show()
    seen = []
    act = window.keyboard.handle_key
    window.keyboard.handle_key = lambda key, mods, repeat=False: (seen.append(int(key)), act(key, mods, repeat))[1]
    for (shortcut, _), (key, mods, _, _) in zip(window.keyboard.shortcuts, SHORTCUTS):
        shortcut.activated.disconnect()
        shortcut.activated.connect(lambda k=key, m=mods: window.keyboard.handle_key(k, m))
    count = user.GetKeyboardLayoutList(0, None)
    layouts = (ctypes.c_void_p * count)()
    user.GetKeyboardLayoutList(count, layouts)
    original = user.GetKeyboardLayout(0)

    def run():
        hwnd = int(window.winId())
        try:
            for hkl in layouts:
                user.ActivateKeyboardLayout(hkl, 0)
                user.PostMessageW(hwnd, 0x0051, 0, hkl)  # WM_INPUTLANGCHANGE
                app.processEvents()
                row = []
                for label, vk in KEYS.items():
                    seen.clear()
                    scan = user.MapVirtualKeyW(vk, 0)
                    user.PostMessageW(hwnd, 0x0100, vk, 1 | (scan << 16))  # WM_KEYDOWN
                    user.PostMessageW(hwnd, 0x0101, vk, 1 | (scan << 16) | (3 << 30))  # WM_KEYUP
                    for _ in range(5):
                        app.processEvents()
                    row.append(label if seen.count(ord(label)) == 1 else f"{label}:MISS{seen}")
                print(hex(hkl or 0), " ".join(row))
        finally:
            user.ActivateKeyboardLayout(original, 0)
            window.close()
            app.quit()

    QTimer.singleShot(500, run)
    app.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
