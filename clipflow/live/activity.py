"""Tell the player what the agent does and whether it is still there."""

import ctypes
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from ctypes import wintypes
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from clipflow.core.files import digest_json, write_json_atomic
from clipflow.core.project_folder import settings_file


def _function(library, name, result, *arguments):
    function = getattr(ctypes.WinDLL(library, use_last_error=True), name)
    function.restype = result
    function.argtypes = arguments
    return function


def _identity(folder: Path) -> str:
    return hashlib.sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()


def _name(folder: Path) -> str:
    return "Local\\ClipFlow.Live." + _identity(folder)


def _lock_file(folder: Path, role: str) -> Path:
    """Name a lock outside Windows. It stays out of the project, so copying or deleting an edit never meets it."""
    return settings_file().parent / "players" / f"{_identity(folder)}.{role}.lock"


@contextmanager
def _locked(path: Path, shared: bool = False, wait: float = 0.0):
    """Hold a lock that the system drops when its process ends; yields False if others keep it past `wait` seconds."""
    import fcntl

    posix: Any = fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = time.monotonic() + wait
    with path.open("ab") as handle:
        while True:
            try:
                posix.flock(handle.fileno(), (posix.LOCK_SH if shared else posix.LOCK_EX) | posix.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= limit:
                    yield False
                    return
                time.sleep(0.01)
        yield True  # Closing the file releases the lock.


@contextmanager
def listener(folder: Path):
    """Keep an OS-owned registration alive only while the viewer is open."""
    if sys.platform != "win32":
        # Several players may show one folder. The wait outlasts another process asking whether one is open.
        with _locked(_lock_file(folder, "open"), shared=True, wait=1):
            yield
        return
    create = _function(
        "kernel32", "CreateMutexW", wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = create(None, False, _name(folder))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        _close(handle)


def _close(handle):
    _function("kernel32", "CloseHandle", wintypes.BOOL, wintypes.HANDLE)(handle)


@contextmanager
def writer(folder: Path, *, publish: bool = False):
    """Serialize short updates across processes, allowing publication without an open viewer."""
    if not publish and not watched(folder):
        yield False
        return
    if os.name != "nt":
        with _locked(_lock_file(folder, "writer"), wait=0.5) as acquired:
            yield acquired
        return
    # A writer must never register as an open window, even briefly.
    create = _function(
        "kernel32", "CreateMutexW", wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = create(None, False, _name(folder) + ".writer")
    if not handle:
        yield False
        return
    try:
        wait = _function("kernel32", "WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD)
        acquired = wait(handle, 500) in (0, 0x80)  # acquired or abandoned
        try:
            yield acquired
        finally:
            if acquired:
                _function("kernel32", "ReleaseMutex", wintypes.BOOL, wintypes.HANDLE)(handle)
    finally:
        _close(handle)


def watched(folder: Path) -> bool:
    """Tell whether an open player shows this folder."""
    if os.name != "nt":
        path = _lock_file(folder.resolve(), "open")
        if not path.is_file():
            return False
        with _locked(path) as free:
            return not free
    open_mutex = _function(
        "kernel32", "OpenMutexW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = open_mutex(0x00100000, False, _name(folder.resolve()))  # SYNCHRONIZE
    if not handle:
        return False
    _close(handle)
    return True


# Capture the originating call when work outlives MCP dispatch.
worker_completed: ContextVar = ContextVar("worker_completed", default=None)
VERSIONS = ".versions.json"  # Lasting identities of the published files in a Live folder.


def _place(folder: Path) -> str:
    return os.path.normcase(str(folder.resolve()))


@lru_cache(maxsize=64)
def _ledger(path: Path, inode: int, size: int, modified: int) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return {name: row for name, row in data.items()
                if re.fullmatch("/media/[a-f0-9]{64}", row["id"]) and re.fullmatch("[a-f0-9]{64}", row["key"])
                and isinstance(row["place"], str) and all(isinstance(row[field], int) for field in ("size", "modified", "published"))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _versions(folder: Path) -> dict:
    path = folder / VERSIONS
    try:
        info = path.lstat()
    except OSError:
        return {}
    if not stat.S_ISREG(info.st_mode):
        return {}
    return _ledger(path, info.st_ino, info.st_size, info.st_mtime_ns)


def _kept(ledger: dict, folder: Path, name: str, info: os.stat_result) -> Optional[dict]:
    """Return a file's recorded identity, or None for a new or replaced file.

    A copied or moved folder gives its files new inodes and often new times, so there the name and size decide.
    """
    row = ledger.get(name)
    if not row or row["size"] != info.st_size:
        return None
    return row if row["modified"] == info.st_mtime_ns or row["place"] != _place(folder) else None


def revision_key(path: Path) -> str:
    """Identify a published file or its original without reading video bytes."""
    info = path.stat()
    row = _kept(_versions(path.parent), path.parent, path.name, info)
    if row:
        return row["key"]
    return digest_json([os.path.normcase(str(path.resolve())), info.st_ino, info.st_size, info.st_mtime_ns])


def identify(folder: Path, files: dict[Path, os.stat_result]) -> dict[Path, dict]:
    """Give published files lasting identities and record new ones in the folder.

    Notes, descriptions and sessions refer to these, so they survive copying or moving the whole folder.

    Returns:
        For each file its `id` (media URL), `key` and `published` time in nanoseconds.
    """
    ledger, place = _versions(folder), _place(folder)
    rows = {}
    for path, info in files.items():
        row = _kept(ledger, folder, path.name, info)
        if row is None:
            identity = f"{path.name}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
            row = dict(id="/media/" + hashlib.sha256(os.fsencode(identity)).hexdigest(), key=revision_key(path),
                       published=info.st_mtime_ns)
        rows[path] = dict(row, size=info.st_size, modified=info.st_mtime_ns, place=place)
    found = {path.name: row for path, row in rows.items()}
    if any(ledger.get(name) != row for name, row in found.items()):
        try:
            # Entries of files not seen now stay: a folder may be opened while it is still being copied.
            write_json_atomic(folder / VERSIONS, {**ledger, **found})
        except OSError:
            pass  # A read-only folder still plays; its files keep their identities while they stay in place.
    return rows


def link_snapshot(source: Path, snapshot: Path) -> None:
    """Associate later observations of this exact source with its newest snapshot."""
    write_json_atomic(snapshot.parent / f".origin-{revision_key(source)}.json", revision_key(snapshot))


def mark(
    folder: Path, key: str, seconds: float, action: str, note: str, point: Optional[list] = None
) -> None:
    """Write the latest public cue in video seconds with optional normalized image coordinates."""
    if not re.fullmatch("[a-f0-9]{64}", key) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Choose a valid preview and a nonnegative time in seconds.")
    if point is not None and (len(point) != 2 or not all(0 <= x <= 1 for x in point)):
        raise ValueError("Use relative point coordinates from 0 to 1.")
    marker = folder / f".agent-{key}.json"
    now = time.time()
    event = dict(seconds=seconds, action=action[:60], note=note[:400], point=point, updated=now)
    # Keep a short tail so a burst between two desktop refreshes can be followed in order.
    recent = []
    if not marker.is_symlink():
        try:
            previous = json.loads(marker.read_text(encoding="utf8"))
            tail = previous.pop("recent", [])
            if now <= previous["updated"] < now + 1:
                # Sequential writes can share a clock tick on Windows.
                event["updated"] = math.nextafter(previous["updated"], math.inf)
            recent = [cue for cue in [*tail[-30:], previous] if now - 5 <= cue["updated"] < event["updated"]]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
    write_json_atomic(marker, {**event, "recent": recent})


def target(workspace, folder, reference):
    """Return the immutable preview key only when the exact input was published."""
    path = workspace.video(reference, allow_generated=True)
    key = revision_key(path)
    if path.parent != folder:
        alias = folder / f".origin-{key}.json"
        if not alias.is_file() or alias.is_symlink():
            return None
        key = json.loads(alias.read_text(encoding="utf8"))
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None
    return path, key


def report(workspace, action: str, options: dict, result):
    """Reflect successful media observations on their own video clock."""
    try:
        folder = workspace.root / "output/live"
        if not folder.is_dir() or folder.resolve() != folder:
            return None
        route = {
            "segment": "compose_layers.segment",
            "frames": "review_edit.frames",
            "compare": "review_edit.compare",
        }.get(action, action)
        reference = {
            "review_edit.compare": "baseline",
            "review_edit.listen": "path",
            "review_edit.measure": "path",
            "prepare_audio.compare": "path",
            "prepare_audio.separate": "path",
            "design_sound.compare": "base",
        }.get(route, "video")
        source = result["preview"] if route == "review_edit.cut" else options[reference]
        match = target(workspace, folder, source)
        if not match:
            return None
        path, key = match
        point = None
        if route in {
            "compose_layers.segment",
            "compose_layers.audition",
            "compose_layers.key",
            "compose_layers.adjust",
            "compose_layers.add",
        }:
            import av

            with av.open(str(path)) as video:
                stream = video.streams.video[0]
                frame = options.get("seed_frame", options.get("cut_frame"))
                if frame is None:
                    frame = options["start_frame"]
                at = frame / float(stream.average_rate)
                if route == "compose_layers.segment" and options.get("box"):
                    x, y, right, bottom = options["box"]
                    point = [(x + right) / (2 * stream.width), (y + bottom) / (2 * stream.height)]
            note = f"Frame {frame} on the published video."
        elif route == "review_edit.cut":
            at = result["marks"][-1]["time"]
            note = f"Final review sampled {len(result['marks'])} marks."
        elif route == "review_edit.compare":
            at = result["sampled_times"][-1]
            note = f"{options['focus']} - {options['intent']}"
        elif route == "review_edit.frames":
            if not any(item.type == "image" and item.data for item in result):
                return None
            times = json.loads(result[0].text)["sampled_times"]
            at = times[-1]
            note = "Sampled times (s): " + ", ".join(f"{t:.3f}" for t in times)
        elif route == "compose_layers.color":
            at = options["timestamps"][-1]
            note = f"Color analysis requested at {at:.3f}s."
        elif route in {
            "review_edit.listen",
            "review_edit.measure",
            "inspect_scene.view",
            "prepare_audio.compare",
            "prepare_audio.separate",
            "explore_motion.inspect",
            "explore_motion.compare",
            "compose_layers.grade",
            "design_sound.compare",
        }:
            at = options["start"]
            note = f"Range {at:.3f} to {options['end']:.3f} seconds."
        else:
            return None
        mark(folder, key, at, route, note, point)
        return key
    except (
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        ZeroDivisionError,
        RuntimeError,
    ):
        # Optional observations must never block editing.
        return None
