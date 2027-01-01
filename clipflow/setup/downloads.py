"""Download model files and share the progress through small status files, so it outlives the player window.

The download runs in its own process and writes `<settings folder>/downloads/<profile>.json`; any player
reads those files to show a percentage, also after it was closed and opened again.
"""

import errno
import hashlib
import json
import os
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import settings_file

HEARTBEAT_SECONDS = 1.0
STALE_SECONDS = 15.0  # A running file not refreshed for this long belongs to a process that stopped.

_lock = threading.Lock()
_active: Optional["_Download"] = None


def folder() -> Path:
    """Return the folder where running downloads report their progress."""
    return settings_file().parent / "downloads"


def _file(profile: str) -> Path:
    return folder() / f"{profile}.json"


class _Download:
    """One running download: counts bytes and refreshes its status file from a heartbeat thread."""

    def __init__(self, profile: str):
        self.profile = profile
        self.done = 0
        self.total = 0
        self.files: dict[int, tuple[int, int]] = {}  # Per progress bar: (bytes done, bytes total).
        self.started = time.time()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._beat, daemon=True)

    def write_status(self, state: str, **extra) -> None:
        """Write the current byte counts to the status file."""
        done, total = self.done, self.total
        if self.files:
            done += sum(n for n, _ in self.files.values())
            total += sum(t for _, t in self.files.values())
        report = dict(profile=self.profile, state=state, done=done, total=total, pid=os.getpid(),
                      started=self.started, updated=time.time(), **extra)
        write_json_atomic(_file(self.profile), report)

    def _beat(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            with _lock:
                self.write_status("running")


def begin(profile: str) -> None:
    """Start reporting for this process's download of `profile`."""
    global _active
    _active = _Download(profile)
    _active.write_status("running")
    _active.thread.start()
    _hook_hub_bars()


def progress(done: int, total: int) -> None:
    """Record the bytes of a single-stream download. Does nothing outside a reported download."""
    if _active is not None:
        _active.done, _active.total = done, total


def read_bounded(response, size: int) -> bytes:
    """Read a single-stream response and report its progress.

    Args:
        response: Open HTTP response.
        size: Expected bytes. At most one more is read, which shows an oversized file.
    """
    chunks, received = [], 0
    while received <= size and (chunk := response.read(min(1 << 20, size + 1 - received))):
        chunks.append(chunk)
        received += len(chunk)
        progress(min(received, size), size)
    return b"".join(chunks)


def stream(url: str, size: int, sha256: str, out: Path, opener: Optional[Callable] = None, *,
           done: int = 0, total: Optional[int] = None) -> Optional[str]:
    """Download one file, checking its size and hash.

    Args:
        url: Address of the file.
        size: Expected bytes.
        sha256: Expected hash as hex digits.
        out: File to write; a failed download leaves a partial one.
        opener: Replaces `urlopen`, with the same arguments.
        done: Bytes of earlier files in the same download, for its progress.
        total: Bytes of the whole download, `size` by default.

    Returns:
        An error word, or `None` when size and hash match.

    Raises:
        OSError: The connection failed or the file could not be written.
    """
    digest, written = hashlib.sha256(), 0
    with (opener or urlopen)(Request(url, headers={"User-Agent": "ClipFlow model setup"}), timeout=60) as response, \
            out.open("wb") as file:
        while chunk := response.read(1 << 20):
            written += len(chunk)
            if written > size:
                return "too_large"
            digest.update(chunk)
            file.write(chunk)
            progress(done + written, total or size)
    if written != size:
        return "incomplete"
    return None if digest.hexdigest() == sha256 else "checksum_mismatch"


def failure(exc: OSError) -> dict:
    """Describe a failed download without its URL, credentials or local paths."""
    if isinstance(exc, HTTPError):
        exc.close()
        return {"http_status": exc.code}
    cause = exc.reason if isinstance(exc, URLError) else exc
    if isinstance(cause, TimeoutError):
        return {"error": "timeout"}
    if isinstance(cause, ssl.SSLError):
        return {"error": "TLS error"}
    if isinstance(cause, socket.gaierror):
        return {"error": "DNS lookup failed"}
    if isinstance(exc, URLError) or isinstance(cause, ConnectionError):
        return {"error": "connection failed"}
    if isinstance(exc, PermissionError):
        return {"error": "permission denied"}
    if exc.errno == errno.ENOSPC:
        return {"error": "disk full"}
    return {"error": type(exc).__name__}


def finish(report: dict) -> None:
    """Write the final state of the download.

    Args:
        report: Model report; `status` `present` gives `done`, anything else `failed` with a reason.
    """
    global _active
    download, _active = _active, None
    if download is None:
        return
    download.stop.set()
    download.thread.join()
    ok = report.get("status") == "present"
    reason = "" if ok else str(report.get("error") or report.get("module") or report.get("status") or "unknown")
    if not ok and report.get("http_status"):
        reason = f"HTTP {report['http_status']}"
    with _lock:
        download.write_status("done" if ok else "failed", reason=reason)


def read(profile: str) -> Optional[dict]:
    """Return the latest status of a download, or `None` without one.

    A running download whose process went quiet reads as `stopped`.
    """
    return _read_report(_file(profile))


def _read_report(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if data.get("state") == "running" and time.time() - float(data.get("updated") or 0) > STALE_SECONDS:
        data["state"] = "stopped"
    return data


def read_all() -> dict[str, dict]:
    """Return every readable download report by model name."""
    return {path.stem: data for path in folder().glob("*.json") if (data := _read_report(path))}


def clear(profile: str) -> None:
    """Forget a finished status once the player has shown it."""
    try:
        _file(profile).unlink()
    except OSError:
        pass


def _hook_hub_bars() -> None:
    """Count bytes from Hugging Face Hub's per-file progress bars, which ClipFlow cannot pass a callback to."""
    try:
        from huggingface_hub.utils import tqdm as hub_tqdm
    except ImportError:
        return
    original = hub_tqdm.update
    if getattr(original, "_clipflow", False):
        return

    def update(bar, n=1):
        result = original(bar, n)
        if _active is not None and getattr(bar, "unit", "") == "B" and bar.total:
            # Disabled bars skip their own count, so keep ours.
            done = _active.files.get(id(bar), (0, 0))[0] + int(n or 0)
            _active.files[id(bar)] = (min(done, int(bar.total)), int(bar.total))
        return result

    update._clipflow = True  # type: ignore[attr-defined]  # Marks the bar as already hooked.
    hub_tqdm.update = update
