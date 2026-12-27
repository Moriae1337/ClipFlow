"""Run resumable, per-folder SFX jobs independently of the editor's render queue."""

import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Condition, Event, Lock
from time import monotonic, time_ns
from typing import Mapping

from clipflow.core.files import digest_json, source_signature
from clipflow.core.sqlite import atomic_write
from clipflow.core.workspace import SHARED_SFX
from clipflow.sound.sfx.indexing.clap_audio import POLICY, pack, unpack
from clipflow.sound.sfx.indexing.index_store import (
    open_index,
    publish,
    read_entries,
    shared_vectors,
    version,
)
from clipflow.sound.sfx.indexing.retrieval import MAX_AGE_SECONDS, hybrid_top, load_snapshot
from clipflow.sound.sfx.metadata import credits
from clipflow.source.catalog.catalog_cache import catalog_lock


@dataclass(frozen=True)
class IndexChanges:
    """Describe changes between two complete sound inventories."""

    added: tuple[str, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: tuple[str, ...]


def plan_index_changes(
    previous: Mapping[str, str],
    current: Mapping[str, str],
) -> IndexChanges:
    """Compare complete path-to-signature inventories without mutation."""
    return IndexChanges(
        added=tuple(
            path for path in current
            if path not in previous
        ),
        changed=tuple(
            path for path, signature in current.items()
            if path in previous and previous[path] != signature
        ),
        removed=tuple(
            path for path in previous
            if path not in current
        ),
        unchanged=tuple(
            path for path, signature in current.items()
            if previous.get(path) == signature
        ),
    )


_SHARED = SHARED_SFX + "/"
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
    with shared_vectors(any(prefix == SHARED_SFX for prefix, _, _ in roots)) as cache:
        _IndexRun(db, scope, local, roots, backend, check, cache).run()


class _IndexRun:
    """Index changed files; only shared-library sounds use the vectors common to all projects.

    Attributes:
        current: Every listed sound and its signature, empty until a new file's turn comes.
        updates: Finished files that the next checkpoint publishes.
        additions: New vectors for the cache common to all projects.
    """

    def __init__(self, db, scope, local, roots, backend, check, cache):
        self.db, self.scope, self.local, self.roots = db, scope, local, roots
        self.backend, self.check, self.cache = backend, check, cache
        self.ws, self.key = local.workspace, _vectors_key(backend)
        self.current: dict[str, str] = {}
        self.updates: list[tuple] = []
        self.additions: list[tuple] = []
        self.indexed = self.reused = self.windows = self.skipped = self.failures = 0

    def run(self):
        self.check()
        pending, removed = self._plan()
        self._commit(not pending, removed)
        last = monotonic()
        for i, path in enumerate(pending):
            self._index(path)
            done = i == len(pending) - 1
            if done or i == 0 or len(self.updates) >= 16 or monotonic() - last >= 0.5:
                self._commit(done)
                last = monotonic()

    def _plan(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Compare the folder with the saved index: the files to read and the entries to drop."""
        self.stamp, entries = read_entries(self.db, self.scope, self.backend.dim, unpack)
        previous = {path: item[0] for path, item in entries.items()}
        self._list(previous)
        changes = plan_index_changes(previous, self.current)
        retry = tuple(p for p in changes.unchanged if entries[p][2] is not None)
        good = [p for p in changes.unchanged if entries[p][2] is None]
        self.indexed = self.reused = len(good)
        self.windows = sum(len(entries[p][1].vectors) for p in good)
        if self.cache is not None and good:
            self._share(good, entries)
        return changes.added + changes.changed + retry, changes.removed + changes.changed + retry

    def _list(self, previous: dict[str, str]):
        rows = self.local.candidates(check=self.check)
        if not self.stamp[0]:
            with atomic_write(self.db):
                self.db.execute("UPDATE sfx_progress SET total=? WHERE scope=?", (len(rows), self.scope))
        for row in rows:
            self.check()
            path = row["path"]
            # New paths cannot be cache hits in this scope. Read them when their turn
            # comes so the first result does not wait for every file's fingerprint.
            self.current[path] = source_signature(self.ws.sound_effect(path)) if path in previous else ""

    def _common_signature(self, path: str) -> str:
        """Identify a shared sound by its reference, wherever the library folder lies."""
        return source_signature(self.ws.sound_effect(path), path)

    def _share(self, paths: list[str], entries: dict):
        """Offer vectors that this project already has to the others."""
        known = {row[0] for row in self.cache.execute("SELECT signature FROM vectors WHERE model=?", (self.key,))}
        with self.cache:
            self.cache.executemany(
                "INSERT OR IGNORE INTO vectors VALUES (?,?,?)",
                (
                    (self.key, signature, pack(entries[p][1], self.backend.dim))
                    for p in paths
                    if p.startswith(_SHARED) and (signature := self._common_signature(p)) not in known
                ),
            )

    def _commit(self, done: bool, delete=()):
        """Publish the finished files unless the library, the model or a file changed meanwhile."""
        self.check()
        if self.roots != self.local.roots() or not self.backend.current():
            raise RuntimeError("Sound library or CLAP model changed. Refresh the index.")
        for path, sig, _, _ in self.updates:
            if source_signature(self.ws.sound_effect(path)) != sig:
                raise RuntimeError("Sound changed during indexing. Refresh the index.")
        with atomic_write(self.db):
            self.stamp = publish(self.db, self.scope, self.stamp[0], self.updates, delete)
            self.db.execute(
                "UPDATE sfx_progress SET state=?,total=?,indexed=?,skipped=?,windows=?,reused=? WHERE scope=?",
                ("ready" if done else "indexing", len(self.current), self.indexed, self.skipped, self.windows,
                 self.reused, self.scope),
            )
        self.updates.clear()
        if self.additions:
            with self.cache:
                self.cache.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)", self.additions)
            self.additions.clear()

    def _index(self, path: str):
        """Queue one file's vectors, or the reason it could not be read."""
        self.check()
        source = self.ws.sound_effect(path)
        if not self.current[path]:
            self.current[path] = source_signature(source)
        common = self._common_signature(path) if self.cache is not None and path.startswith(_SHARED) else None
        found = self._shared_vectors(common) if common else None
        blob = error = None
        try:
            if found:
                (result, blob), hit = found, True
            else:
                result, hit = self.backend.audio(source, self.check)
                blob = pack(result, self.backend.dim)
                if common:
                    self.additions.append((self.key, common, blob))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
            blob, error = None, type(exc).__name__
            self.skipped += 1
            self.failures = 0 if isinstance(exc, ValueError) else self.failures + 1
            if self.failures >= _FAILURE_LIMIT:
                self.updates.append((path, self.current[path], blob, error))
                self._give_up(exc)
        else:
            self.failures = 0
            self.reused += hit
            self.windows += len(result.vectors)
            self.indexed += 1
        self.updates.append((path, self.current[path], blob, error))

    def _shared_vectors(self, signature: str):
        """Return another project's vectors for the same sound, decoded and as stored."""
        row = self.cache.execute(
            "SELECT vector FROM vectors WHERE model=? AND signature=?", (self.key, signature)
        ).fetchone()
        if row:
            try:
                return unpack(row[0], self.backend.dim), row[0]
            except ValueError:
                pass
        return None

    def _give_up(self, exc: Exception):
        """Save what is known and stop: this many failures in a row mean a broken decoder, not bad files."""
        self._commit(False)
        detail = getattr(exc, "stderr", None)
        if detail:
            _LOG.warning("SFX decoder stderr: %r", detail[:500])
        raise RuntimeError(
            f"{self.failures} consecutive SFX failures ({type(exc).__name__}). Check audio decoding and refresh."
        ) from exc


def _vectors_key(backend):
    """Identify vectors by how they were made, not by which folders were searched or where they lie."""
    return digest_json([POLICY, backend.revision, backend.dim])


def index_scope(local, backend):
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
        self._cached = {}  # The project folder and the shared library are searched in turn.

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
        scope, roots = index_scope(local, backend)
        if self.workspace.detached_sfx:
            from clipflow.sound.sfx.worker import control

            return control(self.workspace, scope, local.folders, action, _status)
        with self._guard, open_index(self.workspace) as db:
            status = self._settled_status(db, scope)
            state = status["state"]
            if action == "status":
                if scope in self._running and self._running[scope][0].is_set() and state in _ACTIVE:
                    return dict(status, state="pausing")
                return status
            if action == "pause":
                return self._pause(db, scope, status)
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
            return self._launch(db, scope, roots, local, backend, status)

    def _settled_status(self, db, scope):
        """Read the status once no finished job still holds the scope. Requires the guard."""
        while True:
            if self._closing.is_set():
                raise RuntimeError("SFX index service is closing.")
            with atomic_write(db):
                status = _status(db, scope)
            if scope not in self._running or status["state"] in ("queued", "scanning", "indexing"):
                return status
            # A final commit can precede release of the writer lock. Do not
            # coalesce an immediate refresh with a job that has already ended.
            self._guard.wait()

    def _pause(self, db, scope, status):
        """Ask a running job to pause, or drop it if it has not started. Requires the guard."""
        if status["state"] not in _ACTIVE:
            return status
        if scope not in self._running:
            raise RuntimeError("Pause this SFX job in the MCP process that started it.")
        pause, future, owner = self._running[scope]
        pause.set()
        if not future.cancel():
            return dict(status, state="pausing", partial=True)
        try:
            _state(db, scope, "paused")
        finally:
            self._running.pop(scope)
            owner.close()
        return dict(status, state="paused", partial=True)

    def _launch(self, db, scope, roots, local, backend, status):
        """Queue a job that owns the scope's writer lock until it ends. Requires the guard."""
        owner = ExitStack()
        try:
            owner.enter_context(catalog_lock(self.workspace.cache_path("clap", "index-v1"), "sfx-" + scope))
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
                    if index_scope(local, backend)[0] == scope:
                        self.control(local, backend, "search" if desired else "resume")
                except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
                    _LOG.warning("Cannot resume SFX index. Check the original library and CLAP settings.")

    def search(self, local, backend, query, limit, refresh=False, tags=None):
        """Expose committed coverage while the worker prepares the next files."""
        scope, _ = index_scope(local, backend)
        control = self.control(local, backend, "refresh" if refresh else "search")
        with self._snapshot_lock, open_index(self.workspace) as db, atomic_write(db):
            status = _status(db, scope)
            if self.workspace.detached_sfx and control["partial"]:
                status.update(state=control["state"], partial=True)
            snapshot, source = load_snapshot(db, scope, backend.dim, self._cached.pop(scope, None))
            self._cached = dict([*self._cached.items()][-1:] + [(scope, snapshot)])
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
