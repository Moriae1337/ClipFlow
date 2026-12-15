"""Refresh one workspace sound inventory and rank a stable snapshot."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import time_ns

import numpy as np

from clipflow.application.editing.sfx_index import plan_index_changes
from clipflow.application.editing.sfx_index_store import (
    encode_vector,
    open_index,
    publish,
    read_entries,
    version,
)
from clipflow.infrastructure.json_io import digest_json
from clipflow.infrastructure.source_identity import source_signature

MAX_AGE_SECONDS = 300


@dataclass(frozen=True)
class Snapshot:
    """Keep matrix rows aligned with portable paths and their validated source signatures."""

    paths: tuple[str, ...]
    signatures: tuple[str, ...]
    vectors: np.ndarray
    skipped: tuple[tuple[str, str], ...]
    stamp: tuple[int, int]


def _snapshot(entries, stamp, dim):
    ordered = sorted(entries, key=lambda p: (p.casefold(), p))
    paths = tuple(p for p in ordered if entries[p][2] is None)
    skipped = tuple((p, entries[p][2]) for p in ordered if entries[p][2] is not None)
    vectors = np.empty((len(paths), dim), dtype=np.float32)
    for i, path in enumerate(paths):
        vectors[i] = entries[path][1]
    vectors.flags.writeable = False
    return Snapshot(paths, tuple(entries[p][0] for p in paths), vectors, skipped, stamp)


def _refresh(db, scope, local, roots, stamp, entries, dim, embed):
    """Keep model inference outside the write transaction and reject source races."""
    ws = local.workspace
    previous = {path: entry[0] for path, entry in entries.items()}
    current = {row["path"]: source_signature(ws.sound_effect(row["path"])) for row in local.candidates()}
    changes = plan_index_changes(previous, current)
    retry = tuple(p for p in changes.unchanged if entries[p][2] is not None)
    updates = []
    hits = len(changes.unchanged) - len(retry)
    for path in changes.added + changes.changed + retry:
        source = ws.sound_effect(path)
        try:
            vector, hit = embed(source)
            blob = encode_vector(vector, dim)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
            vector, blob, error = None, None, type(exc).__name__
        else:
            hits += hit
            error = None
        entries[path] = (current[path], vector, error)
        updates.append((path, current[path], blob, error))
    for path in changes.removed:
        del entries[path]
    if roots != local.roots() or any(
        source_signature(ws.sound_effect(path)) != sig for path, sig, _, _ in updates
    ):
        raise RuntimeError("Sound library changed during indexing. Retry with refresh=true.")
    stamp = publish(db, scope, stamp[0], updates, changes.removed)
    return _snapshot(entries, stamp, dim), hits


class SoundIndex:
    """Reuse the last matrix within the CLAP inference lock."""

    def __init__(self):
        self._key = None
        self._snapshot = None

    def load(self, local, model_key, dim, embed, refresh=False):
        """Load persisted vectors or reconcile a complete inventory on demand."""
        ws = local.workspace
        roots = local.roots()
        scope = digest_json([1, model_key, dim, [(s, str(r), str(f)) for s, r, f in roots]])
        with open_index(ws) as db:
            stamp = version(db, scope)
            key = (ws.cache_path("clap", "index-v1"), scope)
            snapshot = self._snapshot if self._key == key else None
            fresh = stamp[0] and 0 <= time_ns() - stamp[1] < MAX_AGE_SECONDS * 1_000_000_000
            if fresh and not refresh and snapshot is not None and snapshot.stamp == stamp:
                return snapshot, len(snapshot.paths), "memory"
            stamp, entries = read_entries(db, scope, dim)
            broken = any(error == "InvalidVector" for _, _, error in entries.values())
            if refresh or not fresh or broken:
                snapshot, hits = _refresh(db, scope, local, roots, stamp, entries, dim, embed)
                status = "refreshed"
            else:
                snapshot = _snapshot(entries, stamp, dim)
                hits, status = len(snapshot.paths), "disk"
            self._key, self._snapshot = key, snapshot
            return snapshot, hits, status


def hybrid_top(snapshot, text_vector, query, limit):
    """Rerank only the stable audio top ten by distinct title terms."""
    scores = snapshot.vectors @ text_vector
    terms = {t for t in re.findall(r"[^\W_]+", query.casefold()) if len(t) >= 3}
    rows = []
    for i in np.argsort(-scores, kind="stable")[:10]:
        path = snapshot.paths[i]
        title = Path(path).stem
        words = set(re.findall(r"[^\W_]+", title.casefold()))
        row = dict(
            provider="local", path=path, title=title, license=None,
            score=float(scores[i]), title_hits=len(terms & words),
        )
        rows.append((row, snapshot.signatures[i]))
    rows.sort(key=lambda pair: -pair[0]["title_hits"])
    return rows[:limit]


def retrieve(index, local, model_key, text_vector, embed, query, limit, refresh):
    """Validate returned paths against current audio before handing them to the editor."""
    for attempt in range(2):
        snapshot, hits, status = index.load(local, model_key, len(text_vector), embed, refresh or bool(attempt))
        ranked = hybrid_top(snapshot, text_vector, query, limit)
        try:
            valid = all(source_signature(local.workspace.sound_effect(row["path"])) == sig for row, sig in ranked)
        except (FileNotFoundError, ValueError):
            valid = False
        if valid:
            return dict(
                method="hybrid",
                results=[row for row, _ in ranked],
                matched=len(snapshot.paths),
                catalog_total=len(snapshot.paths) + len(snapshot.skipped),
                truncated=False,
                skipped=[dict(path=p, reason=e) for p, e in snapshot.skipped],
                cache_hits=hits,
                index_status=status,
                generation=snapshot.stamp[0],
                indexed_at_unix_s=snapshot.stamp[1] / 1_000_000_000,
                refresh_after_s=MAX_AGE_SECONDS,
            )
    raise RuntimeError("Selected audio changed during search. Retry with refresh=true.")
