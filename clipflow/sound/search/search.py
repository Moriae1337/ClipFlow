"""Find local sounds by description while a background process keeps their index current."""

import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Connection
from threading import Lock
from time import monotonic, sleep

import numpy as np

from clipflow.core import processes
from clipflow.core.files import file_lock
from clipflow.core.sqlite import atomic_write
from clipflow.core.workspace import Workspace
from clipflow.sound.audio import RATE
from clipflow.sound.search.clap import ClapBackend
from clipflow.sound.search.index import (
    FAILURE_LIMIT,
    index_path,
    index_scope,
    open_index,
    read_entries,
    updated,
    vector_key,
)
from clipflow.sound.search.library import (
    Credit,
    LocalSFX,
    credits,
    default_libraries,
    evidence,
    normalize,
    sound_signature,
)

ACTIVE = ("queued", "scanning", "indexing")
# A new process must load CLAP before it publishes the first file.
_FIRST_FILE_SECONDS = 12


@dataclass(frozen=True)
class Snapshot:
    """Map contiguous groups of matrix rows to files using their first row indices."""

    paths: tuple[str, ...]
    signatures: tuple[str, ...]
    vectors: np.ndarray
    skipped: tuple[tuple[str, str], ...]
    stamp: int
    starts: np.ndarray
    spans: np.ndarray


_STARTED: dict[str, subprocess.Popen] = {}  # The last process started here for each index.
_SNAPSHOTS: dict[str, Snapshot] = {}  # The two indexes searched last.
_SNAPSHOT_LOCK = Lock()


def load_snapshot(db: Connection, scope: str, model: str, dim: int, cached: Snapshot | None = None) -> Snapshot:
    """Return the cached vectors while they are current, or read the latest published ones."""
    if cached is not None and cached.stamp == updated(db, scope):
        return cached
    stamp, entries = read_entries(db, scope, model, dim)
    ordered = sorted(entries, key=lambda p: (p.casefold(), p))
    paths = tuple(p for p in ordered if entries[p][2] is None)
    skipped = tuple((p, entries[p][2]) for p in ordered if entries[p][2] is not None)
    sizes = [len(entries[p][1].vectors) for p in paths]
    offsets = np.cumsum([0, *sizes], dtype=np.int64)
    vectors = np.empty((offsets[-1], dim), dtype=np.float32)
    spans = np.empty((offsets[-1], 3), dtype=np.int64)
    for i, path in enumerate(paths):
        part = slice(offsets[i], offsets[i + 1])
        vectors[part] = entries[path][1].vectors
        spans[part] = entries[path][1].spans
    vectors.flags.writeable = spans.flags.writeable = False
    return Snapshot(
        paths, tuple(entries[p][0] for p in paths), vectors, skipped, stamp, offsets[:-1], spans
    )


def hybrid_top(
    snapshot: Snapshot,
    text_vector: np.ndarray,
    query: str,
    limit: int,
    records: dict[int, Credit],
    tags: list[str] | None = None,
) -> list[tuple[dict, str]]:
    """Rank sounds by how they sound and by the words of their titles and credits.

    Args:
        snapshot: Indexed sounds.
        text_vector: Vector of the query.
        query: Words to look for in titles and credits.
        limit: Longest list to return.
        records: Credits by position in the snapshot.
        tags: Tags that a sound must all carry.

    Returns:
        A result with its best window in source seconds and the file's signature, best first.
    """
    scores = snapshot.vectors @ text_vector
    starts = snapshot.starts
    best = np.maximum.reduceat(scores, starts)
    terms = {t for t in normalize(query).split() if len(t) >= 3}

    def title_hits(title: str) -> int:
        return len(terms.intersection(normalize(title).split()))

    hits = evidence(records, query, tags)
    order = np.argsort(-best, kind="stable")[:10].tolist()
    if tags or hits:
        candidates = set(hits) if tags else set(order) | set(hits)

        def priority(i: int) -> tuple[float, int]:
            matches, overlap = hits.get(i, ((), ()))
            bonus = 0.09 * min(len(matches), 3) + 0.035 * min(len(overlap), 4)
            return (-float(best[i]) - bonus - 0.04 * title_hits(Path(snapshot.paths[i]).stem), int(i))

        order = sorted(candidates, key=priority)[:min(limit, 10)]
    rows = []
    for i in order:
        path = snapshot.paths[i]
        title = Path(path).stem
        row = dict(provider="local", title=title, path=path, license=None,
                   score=float(best[i]), title_hits=title_hits(title))
        if i in records:
            item = records[i]
            matched, overlap = hits.get(i, ([], []))
            row.update(item.fields, tags=sorted(item.tags), matched_tags=matched, description_hits=overlap)
        stop = starts[i + 1] if i + 1 < len(starts) else len(scores)
        winner = starts[i] + int(scores[starts[i] : stop].argmax())
        start, end, peak = snapshot.spans[winner]
        row["best_window"] = {"start": int(start) / RATE, "end": int(end) / RATE}
        row["local_peak"] = int(peak) / RATE
        rows.append((row, snapshot.signatures[i]))
    if not tags and not hits:
        rows.sort(key=lambda pair: -pair[0]["title_hits"])
    return rows[:limit]


def _start(ws: Workspace, scope: str) -> subprocess.Popen:
    """Run one indexing pass at low priority. It may outlive this session and ends by itself."""
    flags: dict = {}
    if sys.platform == "win32":
        flags["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    else:
        flags["start_new_session"] = True
    if getattr(sys, "frozen", False):
        cli = Path(sys.executable).with_name("clipflow.exe" if os.name == "nt" else "clipflow")
        command = [str(cli if cli.is_file() else Path(sys.executable)), "sfx-worker", str(ws.root), scope]
    else:
        command = processes.isolated_python(
            "from clipflow.sound.search.index import main; main(*sys.argv[1:])", str(ws.root), scope
        )
    with _log(ws, scope).open("wb") as stream:
        return processes.popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                               env={"OMP_NUM_THREADS": "2", **os.environ}, **flags)


def _log(ws: Workspace, scope: str) -> Path:
    """Return the file that keeps the messages of the last indexing process."""
    return index_path(ws).with_name(f"worker-{scope}")


def _running(ws: Workspace, scope: str) -> bool:
    """Return whether any session indexes this folder, even before its process took the lock."""
    process = _STARTED.get(scope)
    if process is not None and process.poll() is None:
        return True
    try:
        with file_lock(index_path(ws), "sfx-" + scope):
            return False
    except RuntimeError:
        return True


def _crash(ws: Workspace, scope: str) -> str | None:
    """Return why the last process started here died, or `None`."""
    process = _STARTED.get(scope)
    if process is None or not process.poll():
        return None
    try:
        lines = _log(ws, scope).read_text(encoding="utf-8", errors="replace").split("\n")
    except OSError:
        lines = []
    reason = next((line.strip() for line in reversed(lines) if line.strip()), "no log")
    return (f"The sound indexer stopped (exit {process.returncode}): {reason[:300]}. "
            "If ClipFlow was updated, restart its MCP server. Then retry prepare_audio.search with refresh=true.")


def _status(db: Connection, scope: str) -> dict:
    """Read counters from the same transaction as the published files."""
    row = db.execute(
        "SELECT state,total,indexed,skipped,reused,error FROM scopes WHERE scope=?", (scope,)
    ).fetchone()
    state, total, indexed, skipped, reused, error = row or ("idle", None, 0, 0, 0, None)
    if state == "ready" and skipped >= FAILURE_LIMIT and skipped > indexed:
        errors = db.execute(
            "SELECT COUNT(*) FROM files WHERE scope=? AND error IN ('CalledProcessError','TimeoutExpired')",
            (scope,),
        ).fetchone()[0]
        if errors > (indexed + skipped) // 2:
            state = "failed"
            error = "Most recordings failed to decode. Check the decoder and refresh the SFX index."
    return dict(state=state, catalog_total=total, indexed=indexed, skipped_count=skipped, reused=reused,
                error=error, partial=state != "ready" or bool(skipped))


def index_status(local: LocalSFX, backend: ClapBackend) -> dict:
    """Report progress without starting any work."""
    return _control(local, backend, None)


def update_index(local: LocalSFX, backend: ClapBackend, *, refresh: bool = False) -> dict:
    """Start indexing in the background if the folder changed, and report progress.

    Args:
        local: Folders to index.
        backend: Model that makes the vectors.
        refresh: Start even when nothing changed, for example after repairing the decoder.
    """
    return _control(local, backend, refresh)


def _control(local: LocalSFX, backend: ClapBackend, refresh: bool | None) -> dict:
    """Report progress and, unless `refresh` is None, start a pass when one is due."""
    ws = local.workspace
    scope, _ = index_scope(local, backend)
    inventory = None
    if refresh is not None:
        try:
            inventory = local.inventory()
        except OSError as unreadable:  # Let the pass meet the same error and record it.
            inventory = f"unreadable: {unreadable}"
    with open_index(ws) as db, db:
        db.execute("BEGIN IMMEDIATE")
        running = _running(ws, scope)
        report = _status(db, scope)
        if not running and report["state"] in ACTIVE:
            error = _crash(ws, scope)
            report.update(state="failed" if error else "interrupted", error=error)
            db.execute("UPDATE scopes SET state=?,error=? WHERE scope=?", (report["state"], error, scope))
        if inventory is None:
            return report
        known = db.execute("SELECT inventory FROM scopes WHERE scope=?", (scope,)).fetchone()
        changed = known != (inventory,)
        if running:
            return dict(report, partial=report["partial"] or changed)
        if not (refresh or changed or report["state"] == "interrupted"):
            return report
        db.execute(
            "INSERT INTO scopes(scope,folders,inventory,state) VALUES (?,?,?,'queued') "
            "ON CONFLICT(scope) DO UPDATE SET inventory=excluded.inventory,state='queued',error=NULL",
            (scope, json.dumps(local.folders), inventory),
        )
        _STARTED[scope] = _start(ws, scope)
        return dict(report, state="queued", partial=True, error=None)


def _snapshot(db: Connection, scope: str, backend: ClapBackend) -> Snapshot:
    """Return the current vectors, keeping the last two indexes in memory."""
    snapshot = load_snapshot(db, scope, vector_key(backend), backend.dim, _SNAPSHOTS.pop(scope, None))
    _SNAPSHOTS[scope] = snapshot
    while len(_SNAPSHOTS) > 2:
        del _SNAPSHOTS[next(iter(_SNAPSHOTS))]
    return snapshot


def search_index(local: LocalSFX, backend: ClapBackend, query: str, limit: int, refresh: bool = False,
                 tags: list[str] | None = None, *, ready_only: bool = False) -> dict:
    """Rank the files of one index.

    Args:
        local: Folders to search.
        backend: Model that made the vectors.
        query: English description.
        limit: Longest list to return.
        refresh: Index again even when nothing changed.
        tags: Tags that a sound must all carry.
        ready_only: Only read the index, without starting an update.

    Returns:
        `results` and the progress of the index; `partial` marks an answer that can still change.
    """
    ws = local.workspace
    scope, _ = index_scope(local, backend)
    status = None if ready_only else update_index(local, backend, refresh=refresh)
    with _SNAPSHOT_LOCK, open_index(ws) as db, atomic_write(db):
        status = status or _status(db, scope)
        snapshot = _snapshot(db, scope, backend)
    results: list[dict] = []
    if snapshot.paths:
        results = _current(ws, hybrid_top(snapshot, backend.text(query), query, limit,
                                          credits(local, snapshot.paths), tags), status)
    if any(reason == "InvalidVector" for _, reason in snapshot.skipped):
        if not ready_only and status["state"] == "ready":
            status = update_index(local, backend, refresh=True)
        status["partial"] = True
    return dict(
        **status,
        results=results,
        matched=len(snapshot.paths),
        skipped=[dict(path=p, reason=e) for p, e in snapshot.skipped],
        note="Partial results can change. Window bounds and local_peak are source seconds. "
        "Audition before placement. Peak energy may belong to a different event.",
    )


def _current(ws: Workspace, ranked: list[tuple[dict, str]], status: dict) -> list[dict]:
    """Drop files changed since they were indexed and mark the answer as partial."""
    results = []
    for row, signature in ranked:
        try:
            if sound_signature(ws, row["path"]) == signature:
                results.append(row)
                continue
        except (FileNotFoundError, ValueError):
            pass
        status["partial"] = True
    return results


def _joined(libraries: list[LocalSFX], reports: list[dict]) -> dict:
    """Report several folders as one, with the first unfinished state and each folder's own progress."""
    lead = next((r for r in reports if r["state"] != "ready"), reports[-1])
    return dict(lead, partial=any(r["partial"] for r in reports), folders=[
        dict(folder=local.folders[0], **{k: r.get(k) for k in ("state", "indexed", "catalog_total", "error")})
        for local, r in zip(libraries, reports)])


def warm_sounds(ws: Workspace) -> None:
    """Index new files before the first query, if CLAP and a sound folder are set up."""
    try:
        backend, libraries = ClapBackend(ws), default_libraries(ws)
    except ValueError as error:
        logging.getLogger(__name__).info("Sound search is not ready: %s", error)
        return
    for local in libraries:
        update_index(local, backend)


def _wait_for_first_file(ws: Workspace, libraries: list[LocalSFX], reports: list[dict]) -> list[int]:
    """Wait once for all empty indexes and return the positions of those that got their first file."""
    pending = [i for i, r in enumerate(reports) if r["state"] in ACTIVE]
    if not pending:
        return []
    backend = ClapBackend(ws)
    deadline = monotonic() + _FIRST_FILE_SECONDS
    while pending and (remaining := deadline - monotonic()) > 0:
        sleep(min(0.25, remaining))
        for i in pending:
            reports[i].update(index_status(libraries[i], backend))
        ready = [i for i in pending if reports[i]["indexed"]]
        if ready:
            return ready
        pending = [i for i in pending if reports[i]["state"] in ACTIVE]
    return []


def rank_sfx(ws: Workspace, query: str, folders: list[str] | None, limit: int = 5, refresh: bool = False,
             tags: list[str] | None = None) -> dict:
    """Rank local sounds by description, the project's own before the shared library.

    Args:
        ws: Project to search from.
        query: English description.
        folders: Folders to search instead of the default ones.
        limit: Results to return, 1 to 10.
        refresh: Index again even when nothing changed.
        tags: Tags that a sound must all carry.

    Raises:
        ValueError: The query, limit, tags or folders are invalid, or CLAP is not set up.
    """
    libraries = default_libraries(ws) if folders is None else [LocalSFX(ws, folders)]
    if not re.search(r"[^\W_]", query) or not 1 <= limit <= 10:
        raise ValueError("Use a query and a limit of 1–10.")
    if tags and (not isinstance(tags, list) or any(not isinstance(t, str) or not normalize(t) for t in tags)):
        raise ValueError("Use non-empty tag names.")
    backend = ClapBackend(ws)
    # Later indexes start even when the project folder already fills the answer.
    reports = [search_index(local, backend, query, limit, refresh, tags) for local in libraries]
    if not any(r["matched"] for r in reports):
        for i in _wait_for_first_file(ws, libraries, reports):
            reports[i] = search_index(libraries[i], backend, query, limit, False, tags)
    if len(reports) == 1:
        return reports[0]
    # The user's own sounds lead, and at least half of the answer stays for the shared library.
    own, shared = (r["results"] for r in reports)
    first = own[:max(limit // 2, limit - len(shared))]
    return dict(_joined(libraries, reports), results=first + shared[:limit - len(first)],
                matched=sum(r["matched"] for r in reports), skipped=[row for r in reports for row in r["skipped"]])


def ready_sounds(ws: Workspace, query: str) -> list[str]:
    """Return up to ten current matches per indexed library, project first."""
    backend = ClapBackend(ws)
    return [
        row["path"]
        for local in default_libraries(ws)
        for row in search_index(local, backend, query, 10, ready_only=True)["results"]
    ]
