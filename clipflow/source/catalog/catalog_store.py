"""Store and search the shared catalog of videos, shots and descriptions."""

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


def encode_json(value: Any) -> str:
    """Serialize canonical catalog JSON without accepting nonfinite values."""
    return canonical_json_dumps(value)


def payload_identity(value: Any) -> str:
    """Hash the exact canonical JSON bytes used by durable catalog identities."""
    return digest_json(value)


def _finite(value: Any) -> bool:
    """Accept finite built-in numbers while excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


def prepare_motion_profiles(
    profiles: Optional[Iterable[dict[str, Any]]], bounds: Container[tuple[float, float]]
) -> dict[tuple[float, float], dict[str, Any]]:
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
        encode_json(profile)
        result[key] = profile
    return result


def prepare_candidates(
    path: Path, candidates: Iterable[CandidateSegment], analysis_version: str
) -> dict[tuple[float, float], dict[str, Any]]:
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
        prepared[key] = candidate.model_dump(exclude={"asset_id", "file_path"})
        encode_json(prepared[key])
    return prepared


# One published analysis per source. A direct import has no queue manifest.
_SCOPE = """WITH scope AS (
 SELECT a.analysis_id,a.source_id,a.version,p.path FROM sources p
 JOIN analyses a ON a.source_id=p.source_id AND a.version=COALESCE(
   (SELECT v.version FROM analyses v WHERE v.source_id=p.source_id AND v.version=?),
   (SELECT j.analysis_version FROM indexing_jobs j JOIN window_manifests USING(job_id)
    WHERE j.source_id=p.source_id AND j.status='succeeded' ORDER BY j.job_id LIMIT 1),
   (SELECT w.version FROM analyses w WHERE w.source_id=p.source_id AND w.version LIKE ?
    ORDER BY w.rowid LIMIT 1)
 )
)"""


def _scope_params(preferred_version):
    return preferred_version, WINDOW_ANALYSIS_ALGORITHM + "-%"


def preferred_analysis_version(connection, source_id, preferred_version):
    """Select the same published version used for coverage and library search."""
    row = connection.execute(
        _SCOPE + " SELECT version FROM scope WHERE source_id=?",
        (*_scope_params(preferred_version), source_id),
    ).fetchone()
    return row[0] if row else None


# Parents come before the rows that reference them.
_ADOPTED = {
    "sources": "WHERE source_id=?",
    "analyses": "WHERE source_id=? ORDER BY rowid",
    "shots": "JOIN analyses USING(analysis_id) WHERE source_id=?",
    "transcripts": "WHERE source_id=? ORDER BY rowid",
    "speech_segments": "JOIN transcripts USING(transcript_id) WHERE source_id=?",
}


def adopt_earlier(source_id: str, catalog: Union[str, Path]) -> bool:
    """Reuse an analysis made when each workspace kept its own catalog under `workspaces`.

    Speech results are copied too, so Whisper does not run again. Earlier folders stay unchanged.
    """
    catalog = Path(catalog).resolve()
    earlier_catalogs = sorted(catalog.parent.glob("workspaces/*/catalog.sqlite3"))
    if not earlier_catalogs:
        return False
    adopted, speech = False, catalog.parent / "speech-cache"
    with SourceCatalog(catalog) as database:
        for earlier in earlier_catalogs:
            try:
                if not database.adopt(source_id, earlier):
                    continue
                adopted = True
                for entry in earlier.parent.glob("speech-cache/*.json"):
                    if not (speech / entry.name).exists():
                        speech.mkdir(exist_ok=True)
                        shutil.copy2(entry, speech / entry.name)
            except (sqlite3.Error, OSError):
                continue  # an unreadable earlier catalog only means a new analysis
    return adopted


class SourceCatalog:
    """Keep durable analyses in a versioned SQLite file outside cache eviction."""

    def __init__(self, path: Union[str, Path]):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = connect_sqlite(path)
        try:
            migrate(self.connection)
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def adopt(self, source_id: str, earlier: Path) -> bool:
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

    def get_source_analysis(self, source_id: str, legacy_version: str):
        """Read the preferred published snapshot using the library's selection order.

        `file_path` is where the source was last indexed. The same video may lie in several folders,
        so callers read frames from the file they were given instead.
        """
        version = preferred_analysis_version(self.connection, source_id, legacy_version)
        return self.get_analysis(source_id, version) if version is not None else None

    def get_analysis(self, source_id: str, analysis_version: str):
        """Read a complete published snapshot in chronological source order."""
        row = self.connection.execute(
            """SELECT a.analysis_id, s.path FROM analyses a
            JOIN sources s ON s.source_id=a.source_id WHERE a.source_id=? AND a.version=?""",
            (source_id, analysis_version),
        ).fetchone()
        if row is None:
            return None
        analysis_id, path = row
        shots = self.connection.execute(
            """SELECT shot_id, candidate_json, motion_json FROM shots
            WHERE analysis_id=? ORDER BY source_start, source_end, shot_id""",
            (analysis_id,),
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
    ):
        """Atomically publish prepared candidates and optional source-time motion.

        Raises:
            ValueError: Invalid evidence, changed content or conflicting snapshot coverage.
        """
        path = Path(path).resolve()
        prepared = prepare_candidates(path, candidates, analysis_version)
        profiles = prepare_motion_profiles(motion_profiles, prepared)
        source_id = fingerprint_source(path)
        if expected_digest is not None and source_id != expected_digest:
            raise ValueError("Source changed since analysis started")
        analysis_id = payload_identity([source_id, analysis_version])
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
            for key, candidate in prepared.items():
                self.connection.execute(
                    """INSERT INTO shots VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(shot_id) DO UPDATE SET candidate_json=excluded.candidate_json,
                        motion_json=COALESCE(excluded.motion_json, shots.motion_json)""",
                    (
                        payload_identity([analysis_id, *key]),
                        analysis_id,
                        *key,
                        encode_json(candidate),
                        encode_json(profiles[key]) if key in profiles else None,
                    ),
                )
        return self.get_analysis(source_id, analysis_version)
