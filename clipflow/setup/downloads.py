"""Progress of model downloads, shared through small status files so it outlives the player window.

The download runs in its own process and writes `<settings folder>/downloads/<profile>.json`; any player
reads those files to show a percentage, also after it was closed and opened again.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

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


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data), encoding="utf8")
    os.replace(temporary, path)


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

    def status(self, state: str, **extra) -> dict:
        done, total = self.done, self.total
        if self.files:
            done += sum(n for n, _ in self.files.values())
            total += sum(t for _, t in self.files.values())
        return dict(profile=self.profile, state=state, done=done, total=total, pid=os.getpid(),
                    started=self.started, updated=time.time(), **extra)

    def _beat(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            with _lock:
                _write(_file(self.profile), self.status("running"))


def begin(profile: str) -> None:
    """Start reporting for this process's download of `profile`."""
    global _active
    _active = _Download(profile)
    _write(_file(profile), _active.status("running"))
    _active.thread.start()
    _hook_hub_bars()


def progress(done: int, total: int) -> None:
    """Record bytes of a single-stream download; a no-op outside a reported download."""
    if _active is not None:
        _active.done, _active.total = done, total


def read_bounded(response, size: int) -> bytes:
    """Read a single-stream response, reporting progress; at most one byte past `size` shows an oversized file."""
    chunks, received = [], 0
    while received <= size and (chunk := response.read(min(1 << 20, size + 1 - received))):
        chunks.append(chunk)
        received += len(chunk)
        progress(min(received, size), size)
    return b"".join(chunks)


def finish(report: dict) -> None:
    """Write the final state: `done` when the model is present, otherwise `failed` with a reason."""
    global _active
    download, _active = _active, None
    if download is None:
        return
    download.stop.set()
    download.thread.join()
    ok = report.get("status") == "present"
    reason = "" if ok else str(report.get("error") or report.get("module") or report.get("status") or "unknown")
    with _lock:
        _write(_file(download.profile), download.status("done" if ok else "failed", reason=reason))


def read(profile: str) -> Optional[dict]:
    """The latest status of `profile`; a running one whose process went quiet reads as `stopped`."""
    try:
        data = json.loads(_file(profile).read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if data.get("state") == "running" and time.time() - float(data.get("updated") or 0) > STALE_SECONDS:
        data["state"] = "stopped"
    return data


def read_all() -> dict[str, dict]:
    """Return every readable download report by model name."""
    found = {}
    for path in folder().glob("*.json") if folder().is_dir() else ():
        data = read(path.stem)
        if data:
            found[path.stem] = data
    return found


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
