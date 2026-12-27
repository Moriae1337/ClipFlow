"""Store and reuse source shots, motion profiles and earlier workspace analyses."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
from collections.abc import Container, Iterable
from contextlib import closing
from pathlib import Path
from typing import Any, Optional, Union

from clipflow.core.contracts.media import WINDOW_ANALYSIS_ALGORITHM, CandidateSegment
from clipflow.core.files import canonical_json_dumps, digest_json
from clipflow.core.migrations import migrate
from clipflow.core.sqlite import (
    atomic_write,
    connect_sqlite,
)
from clipflow.source.catalog.catalog_cache import fingerprint_source

# Saved cuts can still reference shots from before the windowed detector.
LEGACY_ANALYSIS_VERSION = "source-v1-content-verified-farneback-160x120-step4"


def _finite(value: Any) -> bool:
    """Accept finite built-in numbers while excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


def prepare_motion_profiles(
    profiles: Optional[Iterable[dict[str, Any]]], bounds: Container[tuple[float, float]]
) -> dict[tuple[float, float], str]:
    """Validate measured source-time samples without filling missing evidence."""
    result = {}
    for profile in profiles or []:
        key = (profile["source_start"], profile["source_end"])
        if key not in bounds or key in result:
            raise ValueError("Motion profiles must match distinct supplied candidates")
        if profile.get("complete") is not True:
            raise ValueError("Incomplete motion analysis cannot be published")
        if (
            not isinstance(profile.get("method"), str)
            or not profile["method"].strip()
            or not _finite(profile.get("fps"))
            or profile["fps"] <= 0
        ):
            raise ValueError("Motion profiles need method and source frame rate")
        previous = None
        for sample in profile["samples"]:
            time, score = sample["time"], sample["score"]
            if (
                not _finite(time)
                or not _finite(score)
                or not key[0] <= time < key[1]
                or not 0 <= score <= 1
                or previous is not None
                and time <= previous
            ):
                raise ValueError("Motion samples must be finite, ordered and within source bounds")
            previous = time
        result[key] = canonical_json_dumps(profile)
    return result


def prepare_candidates(
    path: Path, candidates: Iterable[CandidateSegment], analysis_version: str
) -> dict[tuple[float, float], str]:
    """Validate source intervals and JSON before hashing or opening a write transaction.

    Args:
        path: Resolved source path used to reject candidates from other files.
    """
    if not isinstance(analysis_version, str) or not analysis_version.strip() or not candidates:
        raise ValueError("Source analysis needs a version and nonempty candidates")
    prepared = {}
    for candidate in candidates:
        key = (float(candidate.source_start), float(candidate.source_end))
        if (
            Path(candidate.file_path).resolve() != path
            or key in prepared
            or not all(_finite(value) for value in key)
            or not 0 <= key[0] < key[1]
        ):
            raise ValueError("Candidates must identify distinct finite intervals in this source")
        if candidate.peak_motion_time is not None and (
            not _finite(candidate.peak_motion_time) or not key[0] <= candidate.peak_motion_time < key[1]
        ):
            raise ValueError("Motion peak must lie within the source candidate")
        prepared[key] = canonical_json_dumps(candidate.model_dump(exclude={"asset_id", "file_path"}))
    return prepared


# Parents come before the rows that reference them.
_ADOPTED = {
    "sources": "WHERE source_id=?",
    "analyses": "WHERE source_id=? ORDER BY rowid",
    "shots": "JOIN analyses USING(analysis_id) WHERE source_id=?",
    "transcripts": "WHERE source_id=? ORDER BY rowid",
    "speech_segments": "JOIN transcripts USING(transcript_id) WHERE source_id=?",
}


class SourceCatalog:
    """Keep durable analyses in a versioned SQLite file outside cache eviction."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = connect_sqlite(self.path)
        try:
            migrate(self.connection)
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def adopt_earlier(self, source_id: str) -> bool:
        """Reuse shots and cached speech from earlier read-only workspace catalogs."""
        root = self.path.resolve().parent
        adopted, speech = False, root / "speech-cache"
        for earlier in sorted(root.glob("workspaces/*/catalog.sqlite3")):
            try:
                if not self._adopt(source_id, earlier):
                    continue
                adopted = True
                for entry in earlier.parent.glob("speech-cache/*.json"):
                    if not (speech / entry.name).exists():
                        speech.mkdir(exist_ok=True)
                        shutil.copy2(entry, speech / entry.name)
            except (sqlite3.Error, OSError):
                continue  # An unreadable earlier catalog only means a new analysis.
        return adopted

    def _adopt(self, source_id: str, earlier: Path) -> bool:
        """Copy one source's shots and transcripts from an earlier catalog, which is only read.

        Shot and transcript ids depend on content, so saved edits keep pointing at the same rows.

        Returns:
            Whether the earlier catalog knew this source and had the same schema.
        """
        with closing(sqlite3.connect(f"{Path(earlier).resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as old:
            version = "PRAGMA user_version"
            if old.execute(version).fetchone() != self.connection.execute(version).fetchone():
                return False
            rows = {table: old.execute(f"SELECT {table}.* FROM {table} {where}", (source_id,)).fetchall()
                    for table, where in _ADOPTED.items()}
        if not rows["shots"]:
            return False
        with atomic_write(self.connection):
            for table, found in rows.items():
                if found:
                    marks = ",".join("?" * len(found[0]))
                    self.connection.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({marks})", found)
        return True

    def _analysis(self, source_id: str, version: str | None = None):
        """Prefer the requested version, otherwise legacy, published job, then direct import."""
        return self.connection.execute(
            """SELECT a.analysis_id, s.path, a.version FROM analyses a JOIN sources s USING(source_id)
            WHERE a.source_id=:source AND a.version=COALESCE(
                :version,
                (SELECT version FROM analyses WHERE source_id=:source AND version=:legacy),
                (SELECT analysis_version FROM indexing_jobs JOIN window_manifests USING(job_id)
                 WHERE source_id=:source AND status='succeeded' ORDER BY job_id LIMIT 1),
                (SELECT version FROM analyses WHERE source_id=:source AND version LIKE :pattern
                 ORDER BY rowid LIMIT 1)
            )""",
            dict(source=source_id, version=version, legacy=LEGACY_ANALYSIS_VERSION,
                 pattern=WINDOW_ANALYSIS_ALGORITHM + "-%"),
        ).fetchone()

    def shot_count(self, source_id: str) -> int | None:
        """Count stored shots without loading a video's motion samples."""
        row = self._analysis(source_id)
        if row is None:
            return None
        return self.connection.execute("SELECT count(*) FROM shots WHERE analysis_id=?", (row[0],)).fetchone()[0]

    def get_analysis(self, source_id: str, analysis_version: str | None = None, *, include_motion: bool = True):
        """Return shots in source order. The stored path may point to another copy of the video."""
        row = self._analysis(source_id, analysis_version)
        if row is None:
            return None
        analysis_id, path, analysis_version = row
        shots = self.connection.execute(
            """SELECT shot_id, candidate_json, CASE WHEN ? THEN motion_json END FROM shots
            WHERE analysis_id=? ORDER BY source_start, source_end, shot_id""",
            (include_motion, analysis_id),
        ).fetchall()
        return {
            "source_id": source_id,
            "analysis_id": analysis_id,
            "source_path": path,
            "analysis_version": analysis_version,
            "shots": [
                {
                    "shot_id": shot_id,
                    "candidate": {**json.loads(candidate), "asset_id": source_id, "file_path": path},
                    "motion_profile": json.loads(motion) if motion is not None else None,
                }
                for shot_id, candidate, motion in shots
            ],
        }

    def import_source(
        self, path: Path, candidates, *, analysis_version: str, motion_profiles=None, expected_digest=None
    ) -> str:
        """Publish candidates and optional motion atomically and return the source ID.

        Raises:
            ValueError: Invalid evidence, changed content or conflicting snapshot coverage.
        """
        path = Path(path).resolve()
        prepared = prepare_candidates(path, candidates, analysis_version)
        profiles = prepare_motion_profiles(motion_profiles, prepared)
        source_id = fingerprint_source(path)
        if expected_digest is not None and source_id != expected_digest:
            raise ValueError("Source changed since analysis started")
        analysis_id = digest_json([source_id, analysis_version])
        with atomic_write(self.connection):
            existing = self.connection.execute(
                "SELECT source_start, source_end FROM shots WHERE analysis_id=?", (analysis_id,)
            ).fetchall()
            if existing and set(existing) != set(prepared):
                raise ValueError("Conflicting analysis coverage; use a distinct analysis version")
            self.connection.execute(
                "INSERT INTO sources VALUES (?, ?) ON CONFLICT(source_id) DO UPDATE SET path=excluded.path",
                (source_id, str(path)),
            )
            self.connection.execute(
                "INSERT OR IGNORE INTO analyses VALUES (?, ?, ?)", (analysis_id, source_id, analysis_version)
            )
            self.connection.executemany(
                """INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(shot_id) DO UPDATE SET candidate_json=excluded.candidate_json,
                    motion_json=COALESCE(excluded.motion_json, shots.motion_json)""",
                ((digest_json([analysis_id, *key]), analysis_id, *key, candidate, profiles.get(key))
                 for key, candidate in prepared.items()),
            )
        return source_id
