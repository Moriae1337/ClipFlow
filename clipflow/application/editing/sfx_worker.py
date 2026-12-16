"""Coordinate a lightweight folder monitor and disposable CLAP processes."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from time import monotonic, sleep, time

from clipflow.application.editing.sfx_watch import inventory, notifications, writable_by_others
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace
from clipflow.catalog.cache import catalog_lock
from clipflow.infrastructure.sqlite import connect_sqlite

HEARTBEAT = 5
RECONCILE = 300
SETTLE = 2


def _spawn(ws, scope, mode):
    flags = {}
    if os.name == "nt":
        flags["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        flags["start_new_session"] = True
    log = ws.cache_path("clap", f"worker-{scope}")
    with log.open("ab") as stream:
        return subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-m",
                "clipflow.application.editing.sfx_worker",
                "--internal",
                str(ws.root),
                scope,
                mode,
            ],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
            **flags,
        )


def _locked(path, purpose):
    try:
        with catalog_lock(path, purpose):
            return False
    except RuntimeError:
        return True


def control(ws, scope, folders, action, status):
    """Serialize requests, reporting stale workers independently of persisted coverage."""
    from clipflow.application.editing.sfx_index_store import open_index

    path = ws.cache_path("clap", "index-v1")
    with open_index(ws) as db, db:
        db.execute("BEGIN IMMEDIATE")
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
            report.update(
                state=("pausing" if desired == "paused" else "stopping") if writer else desired, partial=True
            )
        elif not writer and not alive and state in ("queued", "scanning", "indexing"):
            report.update(state="interrupted", partial=True)
        elif request > completed and state == "ready":
            report.update(state="queued", partial=True)
        if action == "status":
            return report
        if action in ("pause", "stop"):
            if writer and not alive and not row:
                raise RuntimeError("Pause the legacy index in the MCP process that started it.")
            if state == "idle":
                return report
            target = "paused" if action == "pause" else "stopped"
            db.execute(
                "INSERT INTO sfx_workers(scope,desired) VALUES(?,?) "
                "ON CONFLICT(scope) DO UPDATE SET desired=excluded.desired",
                (scope, target),
            )
            if not writer:
                db.execute("UPDATE sfx_progress SET state=? WHERE scope=?", (target, scope))
            return dict(
                report,
                state=("pausing" if action == "pause" else "stopping") if writer else target,
                partial=True,
            )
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
        db.execute(
            "INSERT OR IGNORE INTO sfx_progress VALUES (?,?,'queued',NULL,0,0,0,0,NULL)",
            (scope, json.dumps(folders)),
        )
        db.execute(
            "INSERT INTO sfx_workers(scope,desired) VALUES(?,'running') "
            "ON CONFLICT(scope) DO UPDATE SET desired='running',request=request+1",
            (scope,),
        )
        if not writer:
            db.execute("UPDATE sfx_progress SET state='queued',error=NULL WHERE scope=?", (scope,))
        if not held:
            _spawn(ws, scope, "watch")
        return dict(report, state="queued", partial=True, error=None)


def _command(db, scope):
    return db.execute("SELECT desired,request FROM sfx_workers WHERE scope=?", (scope,)).fetchone()


def _pass(ws, scope, local, db):
    """Allow only the originally resolved model and folders to publish a generation."""
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from clipflow.application.editing.sfx_background import BackgroundIndex, _scope
    from clipflow.application.editing.sound_search import ClapBackend

    backend = ClapBackend(ws)
    if _scope(local, backend)[0] != scope:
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


def _watch(ws, scope, local, db):
    path = ws.cache_path("clap", "index-v1")
    folders = [folder for _, _, folder in local.roots()]
    child = None
    last = None
    pending = None
    dirty = True
    check_at = beat = retry_at = 0
    attempts = completed = started = 0
    with notifications(folders) as changed:
        while True:
            now = monotonic()
            desired, ticket = _command(db, scope)
            if now >= beat:
                with db:
                    db.execute(
                        "UPDATE sfx_workers SET pid=?,heartbeat=?,child=? WHERE scope=?",
                        (os.getpid(), time(), child.pid if child else None, scope),
                    )
                beat = now + HEARTBEAT
            if changed() and not dirty:
                dirty = True
                pending = None
                check_at = now + SETTLE
            if child and child.poll() is not None:
                state = db.execute("SELECT state FROM sfx_progress WHERE scope=?", (scope,)).fetchone()[0]
                if child.returncode == 0 and state == "ready":
                    completed = started
                    attempts = 0
                    with db:
                        db.execute("UPDATE sfx_workers SET completed=? WHERE scope=?", (completed, scope))
                elif desired == "running":
                    attempts += 1
                    dirty = True
                    last = None
                    retry_at = check_at = now + 2**attempts
                    if attempts >= 3:
                        with db:
                            db.execute(
                                "UPDATE sfx_progress SET state='failed',error=COALESCE(error,?) WHERE scope=?",
                                (f"Index pass failed (exit {child.returncode})", scope),
                            )
                        return
                child = None
                beat = 0
            if child is None and desired != "running":
                if not _locked(path, "sfx-" + scope):
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        if _command(db, scope)[0] != desired:
                            continue
                        db.execute(
                            "UPDATE sfx_progress SET state=? WHERE scope=? AND state!=?",
                            (desired, scope, desired),
                        )
                        if desired == "stopped":
                            db.execute("UPDATE sfx_workers SET pid=NULL WHERE scope=?", (scope,))
                            return
                sleep(1)
                continue
            if child is None and now >= retry_at and (now >= check_at or (ticket != completed and not dirty)):
                if _locked(path, "sfx-" + scope):
                    sleep(1)
                    continue
                try:
                    current = inventory(folders)
                except FileNotFoundError:
                    check_at = now + SETTLE
                    sleep(1)
                    continue
                if current == last and ticket == completed:
                    dirty = False
                    check_at = now + RECONCILE
                elif current != pending:
                    dirty = True
                    pending = current
                    check_at = now + SETTLE
                elif any(
                    writable_by_others(p) for p, v in current.items() if last is None or last.get(p) != v
                ):
                    check_at = now + SETTLE
                else:
                    started = ticket
                    child = _spawn(ws, scope, "pass")
                    last = current
                    pending = None
                    dirty = False
                    beat = 0
                    check_at = now + RECONCILE
            sleep(0.5 if child else 1)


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
                _watch(ws, scope, local, db)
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

    from clipflow.application.editing.cues import index_sfx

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
    if sys.argv[1:2] == ["--internal"]:
        main(*sys.argv[2:])
    else:
        cli(sys.argv[1:])
