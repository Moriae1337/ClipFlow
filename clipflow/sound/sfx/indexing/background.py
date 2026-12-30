"""Run resumable, per-folder SFX jobs independently of the editor's render queue."""

import json
import logging
import subprocess
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Mapping

from clipflow.core.files import digest_json, source_signature
from clipflow.core.sqlite import atomic_write
from clipflow.core.workspace import SHARED_SFX
from clipflow.sound.mix.pcm import RATE
from clipflow.sound.sfx.indexing.clap_audio import HOP, POLICY, SHORT, WIDTH, pack, unpack
from clipflow.sound.sfx.indexing.index_store import (
    open_index,
    publish,
    read_entries,
    shared_vectors,
    version,
)
from clipflow.sound.sfx.indexing.retrieval import hybrid_top, load_snapshot
from clipflow.sound.sfx.metadata import credits
from clipflow.sound.sfx.worker import RECONCILE, control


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


def index_library(db, scope, local, backend, desired):
    """Publish one pass under the writer lock, checking durable requests between files."""
    current, roots = index_scope(local, backend)
    if current != scope:
        raise ValueError("Library or model binding changed.")

    def check():
        if desired() != "running":
            raise _Stopped()

    try:
        check()
        _state(db, scope, "scanning")
        with shared_vectors(any(prefix == SHARED_SFX for prefix, _, _ in roots)) as cache:
            _IndexRun(db, scope, local, roots, backend, check, cache).run()
    except _Stopped:
        _state(db, scope, "interrupted")
    except Exception as exc:
        _LOG.exception("SFX indexing failed")
        _state(db, scope, "failed", f"{type(exc).__name__}: {exc}"[:500])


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
        self.stamp, entries = read_entries(self.db, self.scope, self.backend.dim)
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
        paths = self.local.paths(check=self.check)
        if not self.stamp[0]:
            with atomic_write(self.db):
                self.db.execute("UPDATE sfx_progress SET total=? WHERE scope=?", (len(paths), self.scope))
        for path in paths:
            self.check()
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
    """Control the folder monitor and cache searchable snapshots for one workspace."""

    def __init__(self, workspace):
        self.workspace = workspace
        self._snapshot_lock = Lock()
        self._cached = {}

    def control(self, local, backend, action):
        """Start, poll or pause a scope without waiting for audio inference."""
        scope, _ = index_scope(local, backend)
        return control(self.workspace, scope, local.folders, action, _status)

    def resume(self, resolve):
        """Resume work from a previous MCP session only with the original authorized roots."""
        if not self.workspace.cache_path("clap", "index-v1").is_file():
            return
        with open_index(self.workspace) as db:
            rows = db.execute(
                "SELECT scope,folders FROM sfx_progress JOIN sfx_workers USING(scope) WHERE desired='running'"
            ).fetchall()
        for scope, folders in rows:
            try:
                local, backend = resolve(json.loads(folders))
                if index_scope(local, backend)[0] == scope:
                    self.control(local, backend, "search")
            except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
                _LOG.warning("Cannot resume SFX index. Check the original library and CLAP settings.")

    def search(self, local, backend, query, limit, refresh=False, tags=None, *, ready_only=False):
        """Rank committed files without starting or refreshing a worker in `ready_only` mode."""
        scope, _ = index_scope(local, backend)
        control = None if ready_only else self.control(local, backend, "refresh" if refresh else "search")
        with self._snapshot_lock, open_index(self.workspace) as db, atomic_write(db):
            status = _status(db, scope)
            if control and control["partial"]:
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
            if not ready_only and status["state"] == "ready":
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
            refresh_after_s=RECONCILE,
            window_seconds=SHORT / RATE,
            long_window_seconds=WIDTH / RATE,
            hop_seconds=HOP / RATE,
            note="Partial results can change. Window bounds and local_peak are source seconds. "
            "Audition before placement. Peak energy may belong to a different event.",
        )
