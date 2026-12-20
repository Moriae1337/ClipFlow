"""Rank newly authored VFX against synthetic samples, with an independent pixel check."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Callable

import cv2
import numpy as np

from clipflow.application.editing import vfx_fingerprints as fp
from clipflow.application.editing.vfx_catalog import builtins
from clipflow.infrastructure.data_paths import cache_root, library_root
from clipflow.infrastructure.json_io import digest_json

# Bump when sampling, operators or the verification plate change.
_VERSION = f"visual-1/{np.__version__}/{cv2.__version__}"
_LOCK = Lock()
_SHAPE = (fp.N, fp.H, fp.W, 4)


@dataclass(frozen=True)
class Sample:
    """A renderer operates only on supplied synthetic inputs. None means cache only."""

    key: str
    revision: str
    frames: int
    render: Callable | None
    python: bool = False


@lru_cache(maxsize=1)
def native_samples():
    """Expand authored settings once per process without rendering at startup."""
    result = []
    for card in builtins():
        config, body = fp.settings(card, fp.N)
        result.append(
            Sample(
                card.key,
                digest_json([card.route, config, body]),
                fp.N,
                partial(fp.render, card, config, body),
            )
        )
    return tuple(result)


def database(workspace: Path) -> Path:
    """Share synthetic reference data, falling back to the project without configuration."""
    root = cache_root()
    if root is None:
        shared = library_root()
        root = shared / ".cache" if shared is not None else workspace / ".clipflow-cache"
    path = root / "vfx" / "fingerprints.sqlite"
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Expected an unredirected VFX cache path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=2)
def _plates(count):
    indices = np.rint(np.linspace(0, fp.N - 1, count)).astype(int)
    return fp.plates(count), [[side[i] for i in indices] for side in fp.unseen(fp.N)]


def _probe(sample):
    """Use a fourth, unseen input at the original sampling rate."""
    _, pair = _plates(sample.frames)
    return fp.pixels(sample.render(*pair))


def _entry(db, sample):
    key = digest_json([_VERSION, sample.key, sample.revision, sample.frames])
    row = db.execute("SELECT vector, probe, checksum FROM samples WHERE key=?", (key,)).fetchone()
    # A trusted caller can probe different parameters for the same package.
    if row and not (sample.python and sample.render is not None):
        data, probe, checksum = row
        if (
            isinstance(data, bytes)
            and len(data) == fp.VECTOR_SIZE * 4
            and isinstance(probe, bytes)
            and len(probe) == (int(np.prod(_SHAPE)) if sample.python else 0)
            and sha256(data + probe).hexdigest() == checksum
        ):
            return np.frombuffer(data, dtype="<f4"), probe
    if sample.render is None:
        return None
    plates, _ = _plates(sample.frames)
    vector, _, _ = fp.fingerprint(sample.render(a, b) for a, b in plates)
    data = vector.astype("<f4", copy=False).tobytes()
    probe = _probe(sample).tobytes() if sample.python else b""
    db.execute(
        "INSERT OR REPLACE INTO samples VALUES(?,?,?,?)", (key, data, probe, sha256(data + probe).hexdigest())
    )
    return vector, probe


def _compare(db, target, others):
    db.execute(
        "CREATE TABLE IF NOT EXISTS samples(key TEXT PRIMARY KEY, vector BLOB, probe BLOB, checksum TEXT)"
    )
    query = _entry(db, target)
    if query is None:
        return dict(status="source_only", reason="Supply a trusted render and params for visual checks.")
    vec, probe = query
    if not vec.any():
        return dict(status="no_change", reason="No visible change on the reference plates.")
    candidates = []
    compared = 0
    skipped = 0
    for item in (*native_samples(), *others):
        if item.key == target.key:
            continue
        try:
            entry = _entry(db, item)
            if entry is None or not entry[0].any():
                skipped += 1
                continue
            score = float(np.clip(vec @ entry[0], -1, 1))
            compared += 1
            # Bound retained RGBA buffers even for a large personal library.
            candidates.append((score, item, entry[1]))
            candidates.sort(key=lambda row: (-row[0], row[1].key))
            del candidates[5:]
        except (ValueError, ArithmeticError, cv2.error):
            skipped += 1
    reference = np.frombuffer(probe, np.uint8).reshape(_SHAPE) if probe else _probe(target)
    matches = []
    for score, item, stored in candidates:
        row = dict(id=item.key, similarity=round(score, 6))
        try:
            other = np.frombuffer(stored, np.uint8).reshape(_SHAPE) if stored else _probe(item)
            left, right = reference, other
            if item.frames != target.frames:
                # Only compare instants that received identical input frames.
                _, i, j = np.intersect1d(
                    np.rint(np.linspace(0, fp.N - 1, target.frames)),
                    np.rint(np.linspace(0, fp.N - 1, item.frames)),
                    return_indices=True,
                )
                left, right = left[i], right[j]
                row.update(shared_frames=len(i))
            error = int(cv2.absdiff(left.reshape(-1, 4), right.reshape(-1, 4)).max())
            row.update(max_error=error, pixel_match=error <= 1)
        except (ValueError, ArithmeticError, cv2.error):
            row["verification"] = "unavailable"
        matches.append(row)
    close = any(row.get("pixel_match") or row["similarity"] >= 0.95 for row in matches)
    return dict(
        status="review" if close else "checked",
        compared=compared,
        skipped=skipped,
        candidates=matches,
        **({"next": "Audition close matches on actual footage before keeping a variant."} if close else {}),
    )


def compare_samples(workspace: Path, target: Sample, others: list[Sample]) -> dict:
    """Treat unavailable storage as incomplete evidence, never as proof of uniqueness."""
    with _LOCK:
        try:
            with closing(sqlite3.connect(database(workspace), timeout=3)) as db, db:
                return _compare(db, target, others)
        except (sqlite3.Error, OSError):
            with closing(sqlite3.connect(":memory:")) as db:
                result = _compare(db, target, others)
            return dict(result, cache="unavailable")
