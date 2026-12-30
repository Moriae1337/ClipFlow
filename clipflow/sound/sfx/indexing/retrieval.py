"""Rank complete or partially published SFX snapshots using the best window of each file."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from clipflow.sound.mix.pcm import RATE
from clipflow.sound.sfx.indexing.index_store import read_entries, version
from clipflow.sound.sfx.metadata import evidence, normalize


@dataclass(frozen=True)
class Snapshot:
    """Map contiguous groups of matrix rows to files using their first row indices."""

    paths: tuple[str, ...]
    signatures: tuple[str, ...]
    vectors: np.ndarray
    skipped: tuple[tuple[str, str], ...]
    stamp: tuple[int, int]
    starts: Optional[np.ndarray] = None
    spans: Optional[np.ndarray] = None


def load_snapshot(db, scope, dim, cached=None):
    """Reuse a matching generation or copy the latest committed recording batches."""
    if cached is not None and cached.stamp == version(db, scope):
        return cached, "memory"
    stamp, entries = read_entries(db, scope, dim)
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
    ), "disk"


def hybrid_top(snapshot, text_vector, query, limit, records=None, tags=None):
    """Merge lexical candidates with acoustic leaders, retaining earliest window ties."""
    if not snapshot.paths:
        return []
    scores = snapshot.vectors @ text_vector
    starts = snapshot.starts
    best = np.maximum.reduceat(scores, starts) if starts is not None else scores
    terms = {t for t in normalize(query).split() if len(t) >= 3}

    def title_hits(title):
        return len(terms.intersection(normalize(title).split()))

    records = records or {}
    hits = evidence(records, query, tags)
    order = np.argsort(-best, kind="stable")
    if tags or hits:
        top = set(order[:10])
        candidates = set(hits) if tags else top | set(hits)

        def priority(i):
            matches, overlap = hits.get(i, ((), ()))
            bonus = 0.09 * min(len(matches), 3) + 0.035 * min(len(overlap), 4)
            return (-float(best[i]) - bonus - 0.04 * title_hits(Path(snapshot.paths[i]).stem), int(i))

        order = sorted(candidates, key=priority)[:limit]
    rows = []
    for i in order[:10]:
        path = snapshot.paths[i]
        title = Path(path).stem
        row = dict(provider="local", title=title, path=path, license=None,
                   score=float(best[i]), title_hits=title_hits(title))
        if i in records:
            item = records[i]
            matched, overlap = hits.get(i, ([], []))
            row.update(item.fields, tags=sorted(item.tags), matched_tags=matched, description_hits=overlap)
        if starts is not None:
            stop = starts[i + 1] if i + 1 < len(starts) else len(scores)
            winner = starts[i] + int(scores[starts[i] : stop].argmax())
            start, end, peak = snapshot.spans[winner]
            row["best_window"] = {"start": int(start) / RATE, "end": int(end) / RATE}
            row["local_peak"] = int(peak) / RATE
        rows.append((row, snapshot.signatures[i]))
    if not tags and not hits:
        rows.sort(key=lambda pair: -pair[0]["title_hits"])
    return rows[:limit]
