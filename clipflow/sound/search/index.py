"""Keep sound vectors in SQLite and fill them from a separate process that exits when the folder is done."""

import json
import logging
import subprocess
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from sqlite3 import Connection
from time import monotonic, sleep, time_ns

from clipflow.core.files import digest_json, direct, file_lock
from clipflow.core.paths import cache_root
from clipflow.core.sqlite import atomic_write, connect_sqlite
from clipflow.core.workspace import Workspace
from clipflow.sound.search.clap import POLICY, ClapBackend, pack, unpack
from clipflow.sound.search.library import LocalSFX, sound_signature

FAILURE_LIMIT = 8  # This many failures in a row mean a broken decoder.
_LOG = logging.getLogger(__name__)


def index_path(ws: Workspace) -> Path:
    """Return the database of all projects, which also names the locks of the indexing processes.

    Without a data folder every workspace keeps its own.
    """
    root = cache_root()
    # Its table of vectors is older than the rest, hence the name.
    return direct(root / "clap" / "shared-v2") if root else ws.cache_path("clap", "shared-v2")


@contextmanager
def open_index(ws: Workspace) -> Iterator[Connection]:
    """Open the sound index, creating its tables if needed.

    `vectors` holds each sound once, by model and signature. A scope is one choice of folders and
    model; `files` lists its sounds and `scopes` tells how far their indexing got.
    """
    path = index_path(ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_sqlite(path)) as db:
        with atomic_write(db):
            db.execute(
                "CREATE TABLE IF NOT EXISTS vectors ("
                "model TEXT NOT NULL, signature TEXT NOT NULL, vector BLOB NOT NULL,"
                "PRIMARY KEY(model,signature))"
            )
            # `inventory` is the state of the folders when the last pass started, `updated_ns` the last change.
            db.execute("""
                CREATE TABLE IF NOT EXISTS scopes (
                    scope TEXT PRIMARY KEY NOT NULL,
                    folders TEXT NOT NULL,
                    inventory TEXT NOT NULL,
                    state TEXT NOT NULL,
                    updated_ns INTEGER NOT NULL DEFAULT 0,
                    total INTEGER,
                    indexed INTEGER NOT NULL DEFAULT 0,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    reused INTEGER NOT NULL DEFAULT 0,
                    error TEXT
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS files (
                    scope TEXT NOT NULL REFERENCES scopes(scope) ON DELETE CASCADE,
                    path TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    error TEXT,
                    PRIMARY KEY (scope, path)
                )
            """)
        yield db


def vector_key(backend: ClapBackend) -> str:
    """Identify how vectors were made, whichever folders they came from."""
    return digest_json([POLICY, backend.revision, backend.dim])


def updated(db: Connection, scope: str) -> int:
    """Return when the files of a scope last changed, in Unix nanoseconds, or 0."""
    row = db.execute("SELECT updated_ns FROM scopes WHERE scope=?", (scope,)).fetchone()
    return row[0] if row else 0


def read_entries(db: Connection, scope: str, model: str, dim: int) -> tuple[int, dict[str, tuple]]:
    """Read one consistent list of files and mark missing or damaged vectors for repair.

    Returns:
        The time from `updated` and `path: (signature, windows, error)`, where windows or error is `None`.
    """
    entries = {}
    with atomic_write(db):
        stamp = updated(db, scope)
        for path, signature, error, blob in db.execute(
            "SELECT f.path, f.signature, f.error, v.vector FROM files f "
            "LEFT JOIN vectors v ON v.model=? AND v.signature=f.signature WHERE f.scope=?", (model, scope)
        ):
            windows = None
            if error is None:
                try:
                    windows = unpack(blob, dim)
                except ValueError:
                    error = "InvalidVector"
            entries[path] = (signature, windows, error)
    return stamp, entries


def index_scope(local: LocalSFX, backend: ClapBackend) -> tuple[str, list[tuple[str, Path, Path]]]:
    """Identify an index by its folders and model, and return the resolved folders."""
    roots = local.roots()
    return digest_json(
        [POLICY, backend.revision, backend.dim, [(s, str(r), str(f)) for s, r, f in roots]]
    ), roots


def index_library(db: Connection, scope: str, local: LocalSFX, backend: ClapBackend) -> None:
    """Index new and changed files, recording a failure instead of raising it."""
    current, roots = index_scope(local, backend)
    if current != scope:
        raise ValueError("Library or model binding changed.")
    try:
        _state(db, scope, "scanning")
        _IndexRun(db, scope, local, roots, backend).run()
    except Exception as exc:
        _LOG.exception("SFX indexing failed")
        _state(db, scope, "failed", f"{type(exc).__name__}: {exc}"[:500])


def _state(db: Connection, scope: str, state: str, error: str | None = None) -> None:
    """Record how far indexing got, for searches in other processes."""
    with atomic_write(db):
        db.execute("UPDATE scopes SET state=?, error=? WHERE scope=?", (state, error, scope))


class _IndexRun:
    """Index the changed files of one scope, whose lock the caller holds.

    Attributes:
        current: Every listed sound and its signature, empty until a new file's turn comes.
        files: Finished `(path, signature, error)` rows that the next checkpoint publishes.
        vectors: Their new `(signature, vector)` rows.
    """

    def __init__(self, db: Connection, scope: str, local: LocalSFX, roots: list[tuple[str, Path, Path]],
                 backend: ClapBackend) -> None:
        self.db, self.scope, self.local, self.roots, self.backend = db, scope, local, roots, backend
        self.ws = local.workspace
        self.model = vector_key(backend)
        self.current: dict[str, str] = {}
        self.files: list[tuple[str, str, str | None]] = []
        self.vectors: list[tuple[str, bytes]] = []
        self.indexed = self.reused = self.skipped = self.failures = 0

    def run(self) -> None:
        """Index every changed file, publishing the first result at once and the rest in small batches."""
        pending, removed = self._plan()
        self._commit(not pending, removed)
        last = monotonic()
        for i, path in enumerate(pending):
            self._index(path)
            done = i == len(pending) - 1
            if done or i == 0 or len(self.files) >= 16 or monotonic() - last >= 0.5:
                self._commit(done)
                last = monotonic()

    def _plan(self) -> tuple[list[str], list[str]]:
        """Compare the folder with the saved index: the files to read and the entries to drop."""
        stamp, entries = read_entries(self.db, self.scope, self.model, self.backend.dim)
        paths = self.local.paths()
        if not stamp:
            with atomic_write(self.db):
                self.db.execute("UPDATE scopes SET total=? WHERE scope=?", (len(paths), self.scope))
        for path in paths:
            # Read a new file when its turn comes, so the first result does not wait for all of them.
            self.current[path] = sound_signature(self.ws, path) if path in entries else ""
        good = {path for path, signature in self.current.items()
                if path in entries and entries[path][0] == signature and entries[path][2] is None}
        self.indexed = self.reused = len(good)
        return [path for path in self.current if path not in good], [path for path in entries if path not in good]

    def _commit(self, done: bool, removed: Iterable[str] = ()) -> None:
        """Publish the finished files unless the library, the model or a file changed meanwhile."""
        if self.roots != self.local.roots() or not self.backend.current():
            raise RuntimeError("Sound library or CLAP model changed. Refresh the index.")
        for path, signature, _ in self.files:
            if sound_signature(self.ws, path) != signature:
                raise RuntimeError("Sound changed during indexing. Refresh the index.")
        with atomic_write(self.db):
            self.db.executemany("DELETE FROM files WHERE scope=? AND path=?", ((self.scope, p) for p in removed))
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?,?)",
                                ((self.model, *row) for row in self.vectors))
            self.db.executemany("INSERT OR REPLACE INTO files(scope,path,signature,error) VALUES (?,?,?,?)",
                                ((self.scope, *row) for row in self.files))
            self.db.execute(
                "UPDATE scopes SET state=?,updated_ns=?,total=?,indexed=?,skipped=?,reused=? WHERE scope=?",
                ("ready" if done else "indexing", time_ns(), len(self.current), self.indexed, self.skipped,
                 self.reused, self.scope),
            )
        self.files.clear()
        self.vectors.clear()

    def _index(self, path: str) -> None:
        """Queue one file's vectors, or the reason it could not be read."""
        signature = self.current[path] = self.current[path] or sound_signature(self.ws, path)
        error = None
        if self._known(signature):
            self.failures = 0
            self.reused += 1
            self.indexed += 1
        else:
            try:
                blob = pack(self.backend.audio(self.ws.sound_effect(path)), self.backend.dim)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
                error = type(exc).__name__
                self.skipped += 1
                self.failures = 0 if isinstance(exc, ValueError) else self.failures + 1
                if self.failures >= FAILURE_LIMIT:
                    self.files.append((path, signature, error))
                    self._give_up(exc)
            else:
                self.vectors.append((signature, blob))
                self.failures = 0
                self.indexed += 1
        self.files.append((path, signature, error))

    def _known(self, signature: str) -> bool:
        """Return whether any project already has valid vectors of this sound."""
        row = self.db.execute(
            "SELECT vector FROM vectors WHERE model=? AND signature=?", (self.model, signature)
        ).fetchone()
        try:
            return bool(row and unpack(row[0], self.backend.dim))
        except ValueError:
            return False

    def _give_up(self, exc: Exception) -> None:
        """Save what is known and stop: this many failures in a row mean a broken decoder, not bad files."""
        self._commit(False)
        detail = getattr(exc, "stderr", None)
        if detail:
            _LOG.warning("SFX decoder stderr: %r", detail[:500])
        raise RuntimeError(
            f"{self.failures} consecutive SFX failures ({type(exc).__name__}). Check audio decoding and refresh."
        ) from exc


def main(root: str, scope: str) -> None:
    """Index the folders that a search already recorded.

    Args:
        root: Workspace that asked for it.
        scope: Index ID from `index_scope`.

    Raises:
        ValueError: There is no such index.
    """
    ws = Workspace(Path(root))
    path = index_path(ws)
    with open_index(ws) as db, ExitStack() as stack:
        row = db.execute("SELECT folders FROM scopes WHERE scope=?", (scope,)).fetchone()
        if not row:
            raise ValueError("Unknown SFX scope.")
        try:
            stack.enter_context(file_lock(path, "sfx-" + scope))
        except RuntimeError:
            return  # Another process already indexes this folder.
        while True:
            try:
                stack.enter_context(file_lock(path, "sfx-inference"))
                break
            except RuntimeError:
                sleep(1)  # One model in memory at a time.
        index_library(db, scope, LocalSFX(ws, json.loads(row[0])), ClapBackend(ws))
