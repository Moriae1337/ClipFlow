"""Coordinate a lightweight folder monitor and disposable CLAP processes."""

import ctypes
import json
import os
import subprocess
import sys
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import monotonic, sleep, time

from clipflow.core import processes
from clipflow.core.files import direct
from clipflow.core.sqlite import connect_sqlite
from clipflow.core.workspace import AUDIO_SUFFIXES, Workspace
from clipflow.sound.sfx.registry import LocalSFX
from clipflow.source.catalog.catalog_cache import catalog_lock


@contextmanager
def notifications(folders):
    """Return a nonblocking change probe, falling back to periodic scans on errors."""
    handles = []
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        first = kernel.FindFirstChangeNotificationW
        first.argtypes = (wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD)
        first.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.FindNextChangeNotification.argtypes = (wintypes.HANDLE,)
        kernel.FindCloseChangeNotification.argtypes = (wintypes.HANDLE,)
        for folder in folders:
            # File and directory names, file size and last write time.
            handle = first(str(folder), True, 0x1B)
            if handle and handle != ctypes.c_void_p(-1).value:
                handles.append(handle)

    def changed():
        dirty = False
        for handle in handles.copy():
            status = kernel.WaitForSingleObject(handle, 0)
            if status == 258:
                continue
            dirty = True
            if status != 0 or not kernel.FindNextChangeNotification(handle):
                kernel.FindCloseChangeNotification(handle)
                handles.remove(handle)
        return dirty

    try:
        yield changed
    finally:
        for handle in handles:
            kernel.FindCloseChangeNotification(handle)


def _raise(error):
    raise error


def inventory(folders):
    """Read names, sizes and timestamps only, ignoring redirected subtrees."""
    snapshot = {}
    for folder in folders:
        for base, dirs, files in os.walk(direct(folder), onerror=_raise):
            parent = Path(base)
            dirs[:] = [d for d in dirs if (parent / d).resolve() == parent / d]
            for name in files:
                if os.path.splitext(name)[1].lower() not in AUDIO_SUFFIXES:
                    continue
                path = parent / name
                if not path.is_symlink():
                    st = path.stat()
                    snapshot[str(path)] = (st.st_size, st.st_mtime_ns)
    return snapshot


def writable_by_others(path):
    """Detect open Windows writers before handing a changed file to the decoder."""
    if os.name != "nt":
        return False
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    # Metadata-only opens bypass Windows share checks even with a writer present.
    handle = create(path, 0x80000000, 1, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() in (2, 3, 32, 33)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle(handle)
    return False


HEARTBEAT = 5
RECONCILE = 300
SETTLE = 2
# Isolated mode ignores PYTHONPATH, so name the running copy of ClipFlow instead of the installed one.
_RUN = ("import sys; root = sys.argv.pop(1); root in sys.path or sys.path.insert(0, root); "
        "from clipflow.sound.sfx.worker import main; main(*sys.argv[1:])")
_ENDING = {"paused": "pausing", "stopped": "stopping"}
_MONITORS: dict = {}  # last monitor process started here, by workspace and scope


def _spawn(ws, scope, mode):
    flags = {}
    if os.name == "nt":
        flags["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        flags["start_new_session"] = True
    log = ws.cache_path("clap", f"worker-{scope}")
    with log.open("ab") as stream:
        if getattr(sys, "frozen", False):
            cli = Path(sys.executable).with_name("clipflow.exe" if os.name == "nt" else "clipflow")
            command = [str(cli if cli.is_file() else Path(sys.executable)), "sfx-worker", str(ws.root), scope, mode]
        else:
            command = [
                sys.executable,
                "-I",
                "-c",
                _RUN,
                str(Path(__file__).resolve().parents[3]),
                str(ws.root),
                scope,
                mode,
            ]
        return processes.popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            **flags,
        )


def _crash(ws, scope):
    """Return why the last monitor started by this process died, or None."""
    process = _MONITORS.get((ws.root, scope))
    if process is None or not process.poll():
        return None
    try:
        lines = ws.cache_path("clap", f"worker-{scope}").read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        lines = []
    reason = next((line.strip() for line in reversed(lines) if line.strip()), "no log")
    return (f"The sound indexer stopped (exit {process.returncode}): {reason[:300]}. "
            "If ClipFlow was updated, restart its MCP server. Then use index with action=resume.")


def _locked(path, purpose):
    try:
        with catalog_lock(path, purpose):
            return False
    except RuntimeError:
        return True


def _worker_report(ws, db, scope, status):
    """Merge persisted coverage with what the monitor and writer processes are really doing.

    Returns:
        The report, then the worker row, the index state, whether the monitor lock is held and whether
        the monitor still sends heartbeats.
    """
    path = ws.cache_path("clap", "index-v1")
    report = status(db, scope)
    state = report["state"]
    row = db.execute(
        "SELECT desired,pid,heartbeat,child,request,completed FROM sfx_workers WHERE scope=?", (scope,)
    ).fetchone()
    desired, pid, beat, child, request, completed = row or (None, None, None, None, 0, 0)
    held = bool(pid and _locked(path, "monitor-" + scope))
    alive = bool(held and beat and 0 <= time() - beat < 4 * HEARTBEAT)
    writer = _locked(path, "sfx-" + scope)
    report.update(
        worker_alive=alive,
        worker_pid=pid if alive else None,
        writer_active=writer,
        heartbeat_unix_s=beat,
        index_pid=child if alive else None,
    )
    if desired in ("paused", "stopped"):
        report.update(state=_ENDING[desired] if writer else desired, partial=True)
    elif not writer and not alive and state in ("queued", "scanning", "indexing"):
        report.update(state="interrupted", partial=True)
        error = _crash(ws, scope)
        if error:
            state = "failed"
            report.update(state=state, error=error)
            db.execute("UPDATE sfx_progress SET state='failed',error=? WHERE scope=?", (error, scope))
    elif request > completed and state == "ready":
        report.update(state="queued", partial=True)
    return report, row, state, held, alive


def _request_end(db, scope, target, report):
    """Ask the monitor to pause or stop, applying it at once when nothing writes."""
    writer = report["writer_active"]
    db.execute(
        "INSERT INTO sfx_workers(scope,desired) VALUES(?,?) "
        "ON CONFLICT(scope) DO UPDATE SET desired=excluded.desired",
        (scope, target),
    )
    if not writer:
        db.execute("UPDATE sfx_progress SET state=? WHERE scope=?", (target, scope))
    return dict(report, state=_ENDING[target] if writer else target, partial=True)


def _request_run(db, scope, folders, report):
    """Record a new request for the monitor."""
    db.execute(
        "INSERT OR IGNORE INTO sfx_progress VALUES (?,?,'queued',NULL,0,0,0,0,NULL)",
        (scope, json.dumps(folders)),
    )
    db.execute(
        "INSERT INTO sfx_workers(scope,desired) VALUES(?,'running') "
        "ON CONFLICT(scope) DO UPDATE SET desired='running',request=request+1",
        (scope,),
    )
    if not report["writer_active"]:
        db.execute("UPDATE sfx_progress SET state='queued',error=NULL WHERE scope=?", (scope,))


def control(ws, scope, folders, action, status):
    """Serialize requests, reporting stale workers independently of persisted coverage."""
    from clipflow.sound.sfx.indexing.index_store import open_index

    with open_index(ws) as db, db:
        db.execute("BEGIN IMMEDIATE")
        report, row, state, held, alive = _worker_report(ws, db, scope, status)
        desired = row[0] if row else None
        writer = report["writer_active"]
        # A search can arrive before the warm-up monitor takes its lock.
        if action in ("search", "status") and state == "queued" and report["state"] == "interrupted":
            monitor = _MONITORS.get((ws.root, scope))
            if monitor is not None and monitor.poll() is None:
                return dict(report, state="queued")
        if action == "status":
            return report
        if action in ("pause", "stop"):
            if writer and not alive and not row:
                raise RuntimeError("Pause the legacy index in the MCP process that started it.")
            if state == "idle":
                return report
            return _request_end(db, scope, "paused" if action == "pause" else "stopped", report)
        if action not in ("start", "search", "resume", "refresh"):
            raise ValueError("Unknown SFX indexing action.")
        if action in ("search", "refresh") and (
            desired in ("paused", "stopped") or (not desired and state == "paused")
        ):
            return report
        if action == "search" and state == "failed":
            return report
        if alive and desired == "running" and action != "refresh" and state != "failed":
            return report
        if writer and not row:
            return dict(report, external_worker=True)
        _request_run(db, scope, folders, report)
        if not held:
            _MONITORS[ws.root, scope] = _spawn(ws, scope, "watch")
        return dict(report, state="queued", partial=True, error=None)


def _command(db, scope):
    return db.execute("SELECT desired,request FROM sfx_workers WHERE scope=?", (scope,)).fetchone()


def _pass(ws, scope, local, db):
    """Allow only the originally resolved model and folders to publish a generation."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from clipflow.sound.sfx.indexing.background import BackgroundIndex, index_scope
    from clipflow.sound.sfx.sound_search import ClapBackend

    backend = ClapBackend(ws)
    if index_scope(local, backend)[0] != scope:
        raise ValueError("Library or model binding changed.")
    index = BackgroundIndex(ws)
    try:
        if _command(db, scope)[0] != "running":
            return
        state = index.control(local, backend, "refresh")
        if state.get("external_worker"):
            return
        while db.execute("SELECT state FROM sfx_progress WHERE scope=?", (scope,)).fetchone()[0] in (
            "scanning",
            "indexing",
            "queued",
        ):
            if _command(db, scope)[0] != "running":
                index.control(local, backend, "pause")
                break
            sleep(0.4)
    finally:
        index.close()


class _Monitor:
    """Follow one library's folders and start an index pass when their files settle."""

    def __init__(self, ws, scope, local, db):
        self.ws, self.scope, self.db = ws, scope, db
        self.path = ws.cache_path("clap", "index-v1")
        self.folders = [folder for _, _, folder in local.roots()]
        self.child = None
        self.last = None  # inventory of the last started pass
        self.pending = None  # changed inventory that must stay the same for SETTLE seconds
        self.dirty = True
        self.check_at = self.beat_at = self.retry_at = 0
        self.attempts = self.completed = self.started = 0

    def beat(self, now):
        """Report that the monitor lives, at most once per HEARTBEAT."""
        if now < self.beat_at:
            return
        with self.db:
            self.db.execute(
                "UPDATE sfx_workers SET pid=?,heartbeat=?,child=? WHERE scope=?",
                (os.getpid(), time(), self.child.pid if self.child else None, self.scope),
            )
        self.beat_at = now + HEARTBEAT

    def finish_pass(self, now, desired):
        """Record a pass that ended. Return False after the third failure in a row."""
        code = self.child.returncode
        state = self.db.execute("SELECT state FROM sfx_progress WHERE scope=?", (self.scope,)).fetchone()[0]
        if code == 0 and state == "ready":
            self.completed = self.started
            self.attempts = 0
            with self.db:
                self.db.execute("UPDATE sfx_workers SET completed=? WHERE scope=?", (self.completed, self.scope))
        elif desired == "running":
            self.attempts += 1
            self.dirty = True
            self.last = None
            self.retry_at = self.check_at = now + 2**self.attempts
            if self.attempts >= 3:
                with self.db:
                    self.db.execute(
                        "UPDATE sfx_progress SET state='failed',error=COALESCE(error,?) WHERE scope=?",
                        (f"Index pass failed (exit {code})", self.scope),
                    )
                return False
        self.child = None
        self.beat_at = 0
        return True

    def rest(self, desired):
        """Store a requested pause or stop. Return whether the request still stands."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if _command(self.db, self.scope)[0] != desired:
                return False
            self.db.execute(
                "UPDATE sfx_progress SET state=? WHERE scope=? AND state!=?", (desired, self.scope, desired)
            )
            if desired == "stopped":
                self.db.execute("UPDATE sfx_workers SET pid=NULL WHERE scope=?", (self.scope,))
        return True

    def check_folders(self, now, ticket):
        """Compare the files with the last pass and start a new one once no file is still being written."""
        try:
            current = inventory(self.folders)
        except FileNotFoundError:
            self.check_at = now + SETTLE
            return
        if current == self.last and ticket == self.completed:
            self.dirty = False
            self.check_at = now + RECONCILE
        elif current != self.pending:
            self.dirty = True
            self.pending = current
            self.check_at = now + SETTLE
        elif any(writable_by_others(p) for p, v in current.items() if self.last is None or self.last.get(p) != v):
            self.check_at = now + SETTLE
        else:
            self.started = ticket
            self.child = _spawn(self.ws, self.scope, "pass")
            self.last = current
            self.pending = None
            self.dirty = False
            self.beat_at = 0
            self.check_at = now + RECONCILE

    def run(self):
        """Loop until the library is stopped or indexing keeps failing."""
        with notifications(self.folders) as changed:
            while True:
                now = monotonic()
                desired, ticket = _command(self.db, self.scope)
                self.beat(now)
                if changed() and not self.dirty:
                    self.dirty = True
                    self.pending = None
                    self.check_at = now + SETTLE
                if self.child and self.child.poll() is not None and not self.finish_pass(now, desired):
                    return
                if self.child is None and desired != "running":
                    if not _locked(self.path, "sfx-" + self.scope):
                        if not self.rest(desired):
                            continue
                        if desired == "stopped":
                            return
                elif self.child is None and now >= self.retry_at and (
                    now >= self.check_at or (ticket != self.completed and not self.dirty)
                ):
                    if not _locked(self.path, "sfx-" + self.scope):
                        self.check_folders(now, ticket)
                sleep(0.5 if self.child else 1)


def main(root, scope, mode):
    """Run only persisted scopes in the supplied workspace."""
    ws = Workspace(Path(root))
    path = ws.cache_path("clap", "index-v1")
    with closing(connect_sqlite(path)) as db:
        row = db.execute("SELECT folders FROM sfx_progress WHERE scope=?", (scope,)).fetchone()
        if not row or len(scope) != 64 or any(c not in "0123456789abcdef" for c in scope):
            raise ValueError("Unknown SFX scope.")
        local = LocalSFX(ws, json.loads(row[0]))
        with ExitStack() as stack:
            if mode == "pass":
                while _command(db, scope)[0] == "running":
                    try:
                        stack.enter_context(catalog_lock(path, "sfx-inference"))
                    except RuntimeError:
                        sleep(1)
                        continue
                    _pass(ws, scope, local, db)
                    break
                return
            try:
                stack.enter_context(catalog_lock(path, "monitor-" + scope))
            except RuntimeError:
                return
            try:
                _Monitor(ws, scope, local, db).run()
            except Exception as exc:
                with db:
                    db.execute(
                        "UPDATE sfx_progress SET state='failed',error=? WHERE scope=?",
                        (str(exc)[:500], scope),
                    )
                raise
            finally:
                with db:
                    db.execute(
                        "UPDATE sfx_workers SET pid=NULL,heartbeat=NULL,child=NULL WHERE scope=?", (scope,)
                    )


def cli(argv):
    """Start an independent monitor outside clients that close entire process trees."""
    import argparse

    from clipflow.sound.sfx.sound_cues import index_sfx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--folder", action="append", required=True)
    parser.add_argument(
        "--action", choices=("start", "status", "resume", "pause", "stop", "refresh"), default="status"
    )
    args = parser.parse_args(argv)
    ws = Workspace(args.workspace)
    ws.detached_sfx = True
    print(json.dumps(index_sfx(ws, args.folder, args.action)))


if __name__ == "__main__":
    cli(sys.argv[1:])
