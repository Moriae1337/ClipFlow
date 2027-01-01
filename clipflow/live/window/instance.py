"""Relay desktop launches to the existing Live window over a user-only local socket."""

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QTimer
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from clipflow.live import presence


def _allow_foreground(socket: QLocalSocket) -> None:
    """Pass the launcher's permission to take focus to the Windows player."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    pid = wintypes.DWORD()
    pipe = wintypes.HANDLE(socket.socketDescriptor())
    if ctypes.windll.kernel32.GetNamedPipeServerProcessId(pipe, ctypes.byref(pid)):
        ctypes.windll.user32.AllowSetForegroundWindow(pid)


def forward(folder: Optional[Path]) -> int:
    """Raise the existing player, optionally selecting an explicit Live folder."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        socket = QLocalSocket()
        socket.connectToServer(presence.player_name())
        if socket.waitForConnected(200):
            break
        # The owner may still be starting its listener.
        time.sleep(0.05)
    else:
        raise OSError("ClipFlow Live is already running but could not be reached.")
    _allow_foreground(socket)
    socket.write(json.dumps(str(folder) if folder else None).encode() + b"\n")
    if not socket.waitForReadyRead(5000) or socket.readAll().data() != b"1":
        raise OSError("ClipFlow Live could not open the request in the existing window.")
    return 0


def _receive(socket: QLocalSocket, activate: Callable[[Optional[Path]], bool]) -> None:
    def read():
        if not socket.canReadLine():
            return
        try:
            value = json.loads(socket.readLine().data())
            folder = None if value is None else Path(value)
            valid = folder is None or (folder.is_absolute() and folder.is_dir())
            accepted = valid and activate(folder)
        except (OSError, TypeError, ValueError):
            accepted = False
        socket.write(b"1" if accepted else b"0")
        socket.disconnectFromServer()

    socket.setReadBufferSize(256 * 1024)
    socket.disconnected.connect(socket.deleteLater)
    QTimer.singleShot(5000, socket, socket.deleteLater)
    socket.readyRead.connect(read)
    read()


@contextmanager
def listen(activate: Callable[[Optional[Path]], bool]) -> Iterator[None]:
    """Accept launches only while holding the profile's exclusive player lock."""
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    name = presence.player_name()
    if sys.platform != "win32":
        QLocalServer.removeServer(name)  # A crash can leave a Unix socket behind.
    if not server.listen(name):
        # Restricted desktops can deny named pipes. The process lock still prevents duplicates.
        print(f"ClipFlow Live cannot receive launch requests: {server.errorString()}", file=sys.stderr)
        yield
        return

    def accept():
        while server.hasPendingConnections():
            _receive(server.nextPendingConnection(), activate)

    server.newConnection.connect(accept)
    try:
        yield
    finally:
        server.close()
