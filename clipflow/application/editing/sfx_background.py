"""Run resumable, per-folder SFX jobs independently of the editor's render queue."""

import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Condition, Event, Lock
from time import monotonic, time_ns

from clipflow.application.editing.sfx_index import plan_index_changes
from clipflow.application.editing.sfx_index_store import (
    open_index,
    publish,
    read_entries,
    shared_vectors,
    version,
)
from clipflow.application.editing.sfx_metadata import credits
from clipflow.application.editing.sfx_retrieval import MAX_AGE_SECONDS, hybrid_top, load_snapshot
from clipflow.application.editing.sfx_windows import POLICY, pack, unpack
from clipflow.catalog.cache import catalog_lock
from clipflow.infrastructure.json_io import digest_json
from clipflow.infrastructure.source_identity import source_signature
from clipflow.infrastructure.sqlite import atomic_write

_ACTIVE = ("queued", "scanning", "indexing", "interrupted")
_LOG = logging.getLogger(__name__)
_FAILURE_LIMIT = 8


class _Stopped(Exception):
    pass


def _status(db, scope):
    """Read counters from the same transaction as the published generation."""
    row = db.execute(
        "SELECT state,total,indexed,skipped,windows,reused,error FROM sfx_progress WHERE scope=?",
        (scope,),
    ).fetchone()
    state, total, indexed, skipped, windows, reused, error = row or ("idle", None, 0, 0, 0, 0, None)
    generation, updated = version(db, scope)
    processed = indexed + skipped
    if state == "ready" and skipped >= _FAILURE_LIMIT and skipped > indexed:
        errors = db.execute(
            "SELECT COUNT(*) FROM sfx_entries WHERE scope=? AND error IN ('CalledProcessError','TimeoutExpired')",
            (scope,),
        ).fetchone()[0]
        if errors > processed // 2:
            state = "failed"
            error = "Most recordings failed to decode. Check the decoder and refresh the SFX index."
    bar = None
    if total is not None:
        filled = 20 * processed // total if total else 20
        bar = f"[{'#' * filled}{'-' * (20 - filled)}] {processed}/{total}"
    return dict(
        state=state,
        catalog_total=total,
        indexed=indexed,
        skipped_count=skipped,
        processed=processed,
        indexed_windows=windows,
        reused=reused,
        generation=generation,
        error=error,
        indexed_at_unix_s=updated / 1e9 if updated else None,
        progress_percent=round(100 * processed / total, 2) if total else (100 if state == "ready" else 0),
        progress_bar=bar,
        search_available=bool(indexed),
        partial=state != "ready" or bool(skipped),
    )


def _state(db, scope, state, error=None):
    with atomic_write(db):
        db.execute("UPDATE sfx_progress SET state=?, error=? WHERE scope=?", (state, error, scope))


def _build(db, scope, local, roots, backend, check):
    """Checkpoint complete files, never treating a partial folder scan as a deletion."""
    with shared_vectors(all(shared for shared, _, _ in roots)) as cache:
        _index_files(db, scope, local, roots, backend, check, cache)


def _index_files(db, scope, local, roots, backend, check, cache):
    ws = local.workspace
    check()
    stamp, entries = read_entries(db, scope, backend.dim, unpack)
    previous = {path: item[0] for path, item in entries.items()}
    current = {}
    rows = local.candidates(check=check)
    if not stamp[0]:
        with atomic_write(db):
            db.execute("UPDATE sfx_progress SET total=? WHERE scope=?", (len(rows), scope))
    for row in rows:
        check()
        path = row["path"]
        # New paths cannot be cache hits in this scope. Read them when their turn
        # comes so the first result does not wait for every file's fingerprint.
        current[path] = source_signature(ws.sound_effect(path)) if path in previous else ""
    changes = plan_index_changes(previous, current)
    retry = tuple(p for p in changes.unchanged if entries[p][2] is not None)
    pending = changes.added + changes.changed + retry
    removed = changes.removed + changes.changed + retry
    indexed = reused = len(changes.unchanged) - len(retry)
    windows = sum(len(entries[p][1].vectors) for p in changes.unchanged if entries[p][2] is None)
    skipped = 0
    failures = 0
    if cache is not None and reused:
        known = {row[0] for row in cache.execute("SELECT signature FROM vectors WHERE model=?", (scope,))}
        with cache:
            cache.executemany(
                "INSERT OR IGNORE INTO vectors VALUES (?,?,?)",
                (
                    (scope, current[p], pack(entries[p][1], backend.dim))
                    for p in changes.unchanged
                    if entries[p][2] is None and current[p] not in known
                ),
            )
    del entries
    updates = []
    additions = []

    def commit(done, delete=()):
        nonlocal stamp
        check()
        if roots != local.roots() or not backend.current():
            raise RuntimeError("Sound library or CLAP model changed. Refresh the index.")
        for path, sig, _, _ in updates:
            if source_signature(ws.sound_effect(path)) != sig:
                raise RuntimeError("Sound changed during indexing. Refresh the index.")
        with atomic_write(db):
            stamp = publish(db, scope, stamp[0], updates, delete)
            db.execute(
                "UPDATE sfx_progress SET state=?,total=?,indexed=?,skipped=?,windows=?,reused=? WHERE scope=?",
                ("ready" if done else "indexing", len(current), indexed, skipped, windows, reused, scope),
            )
        updates.clear()
        if additions:
            with cache:
                cache.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)", additions)
            additions.clear()

    commit(not pending, removed)
    last = monotonic()
    for i, path in enumerate(pending):
        check()
        source = ws.sound_effect(path)
        if not current[path]:
            current[path] = source_signature(source)
        cached = None
        if cache is not None:
            cached = cache.execute(
                "SELECT vector FROM vectors WHERE model=? AND signature=?", (scope, current[path])
            ).fetchone()
            if cached:
                try:
                    result = unpack(cached[0], backend.dim)
                except ValueError:
                    cached = None
        try:
            if cached:
                blob, hit = cached[0], True
            else:
                result, hit = backend.audio(source, check)
                blob = pack(result, backend.dim)
                if cache is not None:
                    additions.append((scope, current[path], blob))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
            blob, error = None, type(exc).__name__
            skipped += 1
            failures = 0 if isinstance(exc, ValueError) else failures + 1
            if failures >= _FAILURE_LIMIT:
                updates.append((path, current[path], blob, error))
                commit(False)
                detail = getattr(exc, "stderr", None)
                if detail:
                    _LOG.warning("SFX decoder stderr: %r", detail[:500])
                raise RuntimeError(
                    f"{failures} consecutive SFX failures ({error}). Check audio decoding and refresh."
                ) from exc
        else:
            failures = 0
            error = None
            reused += hit
            windows += len(result.vectors)
            indexed += 1
        updates.append((path, current[path], blob, error))
        done = i == len(pending) - 1
        if done or i == 0 or len(updates) >= 16 or monotonic() - last >= 0.5:
            commit(done)
            last = monotonic()


def _scope(local, backend):
    roots = local.roots()
    return digest_json(
        [POLICY, backend.revision, backend.dim, [(s, str(r), str(f)) for s, r, f in roots]]
    ), roots


class BackgroundIndex:
    """Serialize background jobs per workspace without holding the CLAP lock during scans."""

    def __init__(self, workspace):
        self.workspace = workspace
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clipflow-sfx")
        self._closing = Event()
        self._guard = Condition()
        self._running = {}
        self._snapshot_lock = Lock()
        self._cached = (None, None)

    def close(self):
        """Leave unfinished jobs resumable and join before torch shuts down."""
        with self._guard:
            self._closing.set()
        self._pool.shutdown(wait=True)

    def _run(self, scope, roots, local, backend, pause, owner):
        def check():
            if self._closing.is_set() or pause.is_set():
                raise _Stopped()

        try:
            with open_index(self.workspace) as db:
                try:
                    check()
                    _state(db, scope, "scanning")
                    _build(db, scope, local, roots, backend, check)
                except _Stopped:
                    _state(db, scope, "paused" if pause.is_set() else "interrupted")
                except Exception as exc:
                    _LOG.exception("SFX indexing failed")
                    _state(db, scope, "failed", f"{type(exc).__name__}: {exc}"[:500])
        finally:
            with self._guard:
                try:
                    owner.close()
                finally:
                    self._running.pop(scope, None)
                    self._guard.notify_all()

    def control(self, local, backend, action):
        """Start, poll or pause a scope without waiting for audio inference."""
        scope, roots = _scope(local, backend)
        if self.workspace.detached_sfx:
            from clipflow.application.editing.sfx_worker import control

            return control(self.workspace, scope, local.folders, action, _status)
        with self._guard, open_index(self.workspace) as db:
            if self._closing.is_set():
                raise RuntimeError("SFX index service is closing.")
            while True:
                with atomic_write(db):
                    status = _status(db, scope)
                state = status["state"]
                if scope not in self._running or state in ("queued", "scanning", "indexing"):
                    break
                # A final commit can precede release of the writer lock. Do not
                # coalesce an immediate refresh with a job that has already ended.
                self._guard.wait()
                if self._closing.is_set():
                    raise RuntimeError("SFX index service is closing.")
            if action == "status":
                if scope in self._running and self._running[scope][0].is_set() and state in _ACTIVE:
                    return dict(status, state="pausing")
                return status
            if action == "pause":
                if scope in self._running and state in _ACTIVE:
                    pause, future, owner = self._running[scope]
                    pause.set()
                    if future.cancel():
                        try:
                            _state(db, scope, "paused")
                        finally:
                            self._running.pop(scope)
                            owner.close()
                        return dict(status, state="paused", partial=True)
                    return dict(status, state="pausing", partial=True)
                if state in _ACTIVE:
                    raise RuntimeError("Pause this SFX job in the MCP process that started it.")
                return status
            if action not in ("start", "refresh", "resume", "search"):
                raise ValueError("Unknown SFX indexing action.")
            if scope in self._running:
                return status
            if action == "search" and state in ("paused", "stopped", "failed"):
                return status
            if action != "refresh" and state == "ready":
                age = time_ns() / 1e9 - status["indexed_at_unix_s"]
                if 0 <= age < MAX_AGE_SECONDS:
                    return status
            owner = ExitStack()
            try:
                owner.enter_context(
                    catalog_lock(self.workspace.cache_path("clap", "index-v1"), "sfx-" + scope)
                )
            except RuntimeError:
                return dict(status, external_worker=True)
            try:
                with atomic_write(db):
                    db.execute(
                        "INSERT INTO sfx_progress VALUES (?,?,'queued',NULL,0,0,0,0,NULL) "
                        "ON CONFLICT(scope) DO UPDATE SET state='queued',error=NULL",
                        (scope, json.dumps(local.folders)),
                    )
                pause = Event()
                future = self._pool.submit(self._run, scope, roots, local, backend, pause, owner)
                self._running[scope] = pause, future, owner
            except BaseException:
                self._running.pop(scope, None)
                owner.close()
                raise
            return dict(status, state="queued", partial=True, error=None)

    def resume(self, resolve):
        """Resume work from a previous MCP session only with the original authorized roots."""
        if not self.workspace.cache_path("clap", "index-v1").is_file():
            return
        with open_index(self.workspace) as db:
            rows = db.execute(
                "SELECT scope,folders,state,desired FROM sfx_progress LEFT JOIN sfx_workers USING(scope)"
            ).fetchall()
        for scope, folders, state, desired in rows:
            if desired == "running" or (desired is None and state in _ACTIVE):
                try:
                    local, backend = resolve(json.loads(folders))
                    if _scope(local, backend)[0] == scope:
                        self.control(local, backend, "search" if desired else "resume")
                except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
                    _LOG.warning("Cannot resume SFX index. Check the original library and CLAP settings.")

    def search(self, local, backend, query, limit, refresh=False, tags=None):
        """Expose committed coverage while the worker prepares the next files."""
        scope, _ = _scope(local, backend)
        control = self.control(local, backend, "refresh" if refresh else "search")
        with self._snapshot_lock, open_index(self.workspace) as db, atomic_write(db):
            status = _status(db, scope)
            if self.workspace.detached_sfx and control["partial"]:
                status.update(state=control["state"], partial=True)
            key, cached = self._cached
            snapshot, source = load_snapshot(db, scope, backend.dim, cached if key == scope else None)
            self._cached = scope, snapshot
        results = []
        stale = False
        if snapshot.paths:
            ranked = hybrid_top(snapshot, backend.text(query), query, limit, credits(local, snapshot.paths), tags)
            for row, signature in ranked:
                try:
                    if source_signature(self.workspace.sound_effect(row["path"])) == signature:
                        results.append(row)
                        continue
                except (FileNotFoundError, ValueError):
                    pass
                stale = True
        if stale or any(reason == "InvalidVector" for _, reason in snapshot.skipped):
            if status["state"] == "ready":
                status = self.control(local, backend, "refresh")
            status["partial"] = True
        return dict(
            **status,
            method="hybrid",
            results=results,
            matched=len(snapshot.paths),
            truncated=False,
            skipped=[dict(path=p, reason=e) for p, e in snapshot.skipped],
            cache_hits=len(snapshot.paths),
            index_status=source,
            refresh_after_s=MAX_AGE_SECONDS,
            window_seconds=10.0,
            long_window_seconds=2.0,
            hop_seconds=1.0,
            note="Partial results can change. Window bounds and local_peak are source seconds. "
            "Audition before placement. Peak energy may belong to a different event.",
        )
