"""Persist versioned source observations with content-based identities."""

import json
from pathlib import Path

from clipflow.catalog.cache import fingerprint_source as fingerprint_source
from clipflow.catalog.payloads import (
    encode_json,
    payload_identity,
    prepare_candidates,
    prepare_motion_profiles,
    validate_description_result,
)
from clipflow.catalog.search import (
    check_description_index,
    index_ready_description,
    rebuild_description_index,
)
from clipflow.infrastructure.migrations import migrate
from clipflow.infrastructure.sqlite import atomic_write, connect_sqlite


class SourceCatalog:
    """Keep durable analyses in a versioned SQLite file outside cache eviction."""

    def __init__(self, path: Path):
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

    def get_media_file(self, path: Path):
        """Read one inventoried location without claiming any scene analysis exists."""
        row = self.connection.execute(
            "SELECT source_id, signature_json, metadata_json FROM media_files WHERE path=?",
            (str(Path(path).resolve()),),
        ).fetchone()
        if row is None:
            return None
        return {"source_id": row[0], "signature": json.loads(row[1]), **json.loads(row[2])}

    def save_media_file(self, path: Path, source_id: str, signature, metadata):
        """Commit one checked file without changing existing source analyses or paths."""
        path = str(Path(path).resolve())
        with atomic_write(self.connection):
            self.connection.execute(
                "INSERT INTO sources VALUES (?, ?) ON CONFLICT(source_id) DO NOTHING", (source_id, path)
            )
            self.connection.execute(
                """INSERT INTO media_files VALUES (?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET source_id=excluded.source_id,
                    signature_json=excluded.signature_json, metadata_json=excluded.metadata_json""",
                (path, source_id, encode_json(signature), encode_json(metadata)),
            )

    def prepare_description(self, shot_id, recipe, evidence):
        """Register exact evidence, retaining ready results and raw failed responses."""
        recipe_id = payload_identity(recipe)
        evidence_id = payload_identity({k: v for k, v in evidence.items() if k != "image"})
        key = [shot_id, recipe_id, evidence_id]
        with atomic_write(self.connection):
            self.connection.execute(
                "INSERT OR IGNORE INTO description_recipes VALUES (?,?)", (recipe_id, encode_json(recipe))
            )
            self.connection.execute(
                """INSERT INTO shot_descriptions
                (shot_id,recipe_id,evidence_id,evidence_json,status) VALUES (?,?,?,?,'pending')
                ON CONFLICT(shot_id,recipe_id,evidence_id) DO UPDATE SET
                    evidence_json=excluded.evidence_json,
                    status=CASE WHEN status='ready' THEN 'ready' ELSE 'pending' END,
                    error=CASE WHEN status='ready' THEN error ELSE NULL END""",
                (*key, encode_json(evidence)),
            )
        return self.get_description(key)

    def get_description(self, key):
        """Read one observation together with its original response scene mapping."""
        row = self.connection.execute(
            """SELECT status,description_json,error,raw_response,
            evidence_json,response_index,response_ids_json FROM shot_descriptions
            WHERE shot_id=? AND recipe_id=? AND evidence_id=?""",
            tuple(key),
        ).fetchone()
        if row is None:
            return None
        return {
            "key": list(key),
            "status": row[0],
            "description": json.loads(row[1]) if row[1] is not None else None,
            "error": row[2],
            "raw_response": row[3],
            "evidence": json.loads(row[4]),
            "response_index": row[5],
            "response_ids": json.loads(row[6]) if row[6] is not None else None,
        }

    def descriptions_for(self, shot_id, recipe=None):
        """List observations newest first, optionally restricted to one recipe."""
        recipe_id = payload_identity(recipe) if recipe is not None else None
        rows = self.connection.execute(
            """SELECT shot_id,recipe_id,evidence_id FROM shot_descriptions
            WHERE shot_id=? AND (? IS NULL OR recipe_id=?) ORDER BY rowid DESC""",
            (shot_id, recipe_id, recipe_id),
        ).fetchall()
        return [self.get_description(row) for row in rows]

    def save_description_responses(self, keys, raw_response):
        """Commit a whole raw batch before validation, preserving original local IDs."""
        if not isinstance(raw_response, str):
            raise ValueError("Model response must be text")
        with atomic_write(self.connection):
            for index, key in enumerate(keys):
                changed = self.connection.execute(
                    """UPDATE shot_descriptions SET raw_response=?,
                    response_index=?,response_ids_json=? WHERE shot_id=? AND recipe_id=?
                    AND evidence_id=? AND status='pending'""",
                    (raw_response, index, encode_json(list(range(len(keys)))), *key),
                ).rowcount
                if changed != 1:
                    raise ValueError("Raw response requires a pending description")

    def save_description_response(self, key, raw_response):
        """Commit the raw response for a single-scene request."""
        self.save_description_responses([key], raw_response)

    def finish_description(self, key, *, description=None, error=None):
        """Publish a caller-validated description or an explicit failure."""
        validate_description_result(description, error)
        with atomic_write(self.connection):
            changed = self.connection.execute(
                """UPDATE shot_descriptions SET status=?,
                description_json=?,error=? WHERE shot_id=? AND recipe_id=? AND evidence_id=? AND status<>'ready'""",
                (
                    "ready" if description is not None else "failed",
                    encode_json(description) if description is not None else None,
                    error,
                    *key,
                ),
            ).rowcount
            if changed != 1:
                raise ValueError("Unknown or already ready description")
            if description is not None:
                index_ready_description(self.connection, key)

    def retire_description(self, key):
        """Send a ready description back to pending and out of search, so the next pass describes it again.

        :returns: Whether a ready description was retired.
        """
        with atomic_write(self.connection):
            row = self.connection.execute(
                """SELECT rowid FROM shot_descriptions
                WHERE shot_id=? AND recipe_id=? AND evidence_id=? AND status='ready'""",
                tuple(key),
            ).fetchone()
            if row is None:
                return False
            self.connection.execute("DELETE FROM description_search WHERE rowid=?", (row[0],))
            # The saved raw batch would restore the same false text; drop it with the description.
            self.connection.execute(
                """UPDATE shot_descriptions SET status='pending', description_json=NULL, error=NULL,
                raw_response=NULL, response_index=NULL, response_ids_json=NULL WHERE rowid=?""",
                (row[0],),
            )
        return True

    def rebuild_search_index(self):
        """Restore the derived lexical index without changing source observations."""
        with atomic_write(self.connection):
            rebuild_description_index(self.connection)

    def check_search_index(self):
        """Compare all indexed rows with authoritative ready descriptions."""
        return check_description_index(self.connection)

    def get_source_analysis(self, source_id: str, legacy_version: str):
        """Prefer an existing legacy snapshot, otherwise the first completed window analysis.

        Exact-version get_analysis remains unchanged; partial window evidence stays private.
        Selecting the first completed window recipe keeps existing consumers stable on reruns.
        """
        existing = self.get_analysis(source_id, legacy_version)
        if existing is not None:
            return existing
        row = self.connection.execute(
            """SELECT j.analysis_version FROM indexing_jobs j JOIN window_manifests USING(job_id)
            WHERE j.source_id=? AND j.status='succeeded' ORDER BY j.job_id LIMIT 1""", (source_id,)
        ).fetchone()
        if row is None:
            # Direct single-source indexing publishes windowed analyses without a queue job.
            row = self.connection.execute(
                """SELECT version FROM analyses WHERE source_id=? AND version LIKE 'source-window-v1-%'
                ORDER BY rowid LIMIT 1""", (source_id,)
            ).fetchone()
        return self.get_analysis(source_id, row[0]) if row else None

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

        :raises ValueError: Invalid evidence, changed content or conflicting snapshot coverage.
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
