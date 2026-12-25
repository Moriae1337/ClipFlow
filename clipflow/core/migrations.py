"""One transactional migration history for the local media library."""

import json
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Migration:
    """One version's SQL, introduced tables and optional post-SQL data transform."""

    statements: tuple[str, ...]
    tables: tuple[str, ...]
    after: Optional[Callable] = None


def _v3_index_values(row):
    """Retain the original version-3 description-to-FTS conversion."""
    rowid, shot_id, recipe_id, evidence_id, payload = row
    description = json.loads(payload)
    return (
        rowid,
        shot_id,
        recipe_id,
        evidence_id,
        *(
            description.get(field, "") if isinstance(description.get(field, ""), str) else ""
            for field in ("subject", "action", "final_visible_state")
        ),
    )


def _backfill_v3(connection):
    """Populate the historical search table inside the migration transaction."""
    # Freeze this transform here so runtime search changes cannot rewrite migration history.
    rows = connection.execute("""SELECT rowid,shot_id,recipe_id,evidence_id,description_json
        FROM shot_descriptions WHERE status='ready'""").fetchall()
    connection.execute("DELETE FROM description_search")
    connection.executemany(
        "INSERT INTO description_search(rowid,shot_id,recipe_id,evidence_id,subject,action,final_state) VALUES(?,?,?,?,?,?,?)",
        [_v3_index_values(row) for row in rows],
    )


# Preserve published SQL; append a new version when the database structure changes.
MIGRATIONS: dict[int, Migration] = {
    # Durable source analyses and their chronological shots.
    1: Migration(
        statements=(
            "CREATE TABLE sources(source_id TEXT PRIMARY KEY, path TEXT NOT NULL)",
            "CREATE TABLE analyses(analysis_id TEXT PRIMARY KEY, source_id TEXT NOT NULL "
            "REFERENCES sources(source_id), version TEXT NOT NULL, UNIQUE(source_id, version))",
            "CREATE TABLE shots(shot_id TEXT PRIMARY KEY, analysis_id TEXT NOT NULL REFERENCES analyses(analysis_id), "
            "source_start REAL NOT NULL, source_end REAL NOT NULL, candidate_json TEXT NOT NULL, motion_json TEXT)",
            "CREATE INDEX shots_analysis ON shots(analysis_id, source_start)",
        ),
        tables=("sources", "analyses", "shots"),
    ),
    # Versioned descriptions, exact evidence and recoverable raw responses.
    2: Migration(
        statements=(
            "CREATE TABLE description_recipes(recipe_id TEXT PRIMARY KEY, recipe_json TEXT NOT NULL)",
            """CREATE TABLE shot_descriptions(
            shot_id TEXT NOT NULL REFERENCES shots(shot_id),
            recipe_id TEXT NOT NULL REFERENCES description_recipes(recipe_id),
            evidence_id TEXT NOT NULL, evidence_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pending','ready','failed')),
            description_json TEXT, error TEXT, raw_response TEXT,
            response_index INTEGER, response_ids_json TEXT,
            PRIMARY KEY(shot_id,recipe_id,evidence_id),
            CHECK((status='ready' AND description_json IS NOT NULL AND error IS NULL)
               OR (status IN ('pending','failed') AND description_json IS NULL)),
            CHECK(status<>'failed' OR error IS NOT NULL))""",
        ),
        tables=("description_recipes", "shot_descriptions"),
    ),
    # Derived lexical search; the runner backfills existing ready descriptions.
    3: Migration(
        statements=(
            """CREATE VIRTUAL TABLE description_search USING fts5(
            shot_id UNINDEXED,recipe_id UNINDEXED,evidence_id UNINDEXED,
            subject,action,final_state,tokenize='unicode61')""",
        ),
        tables=("description_search",),
        after=_backfill_v3,
    ),
    # Reusable local embedding recipes and vectors.
    4: Migration(
        statements=(
            "CREATE TABLE embedding_models(model_key TEXT PRIMARY KEY,recipe_json TEXT NOT NULL)",
            """CREATE TABLE text_embeddings(model_key TEXT NOT NULL REFERENCES embedding_models(model_key),
            text_hash TEXT NOT NULL,dimension INTEGER NOT NULL CHECK(dimension>0),vector_json TEXT NOT NULL,
            PRIMARY KEY(model_key,text_hash))""",
        ),
        tables=("embedding_models", "text_embeddings"),
    ),
    5: Migration(
        statements=(
            """CREATE TABLE transcripts (
        transcript_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        transcript_sha256 TEXT NOT NULL,
        original_json TEXT NOT NULL,
        UNIQUE (source_id, transcript_sha256)
    )""",
            """CREATE TABLE speech_segments (
        transcript_id TEXT NOT NULL REFERENCES transcripts(transcript_id),
        segment_index INTEGER NOT NULL CHECK (segment_index >= 0),
        start REAL NOT NULL CHECK (start >= 0),
        end REAL NOT NULL CHECK (end > start),
        text TEXT NOT NULL,
        PRIMARY KEY (transcript_id, segment_index)
    )""",
        ),
        tables=("transcripts", "speech_segments"),
    ),
    6: Migration(
        statements=(
            """CREATE VIRTUAL TABLE speech_search USING fts5(
                transcript_id UNINDEXED, segment_index UNINDEXED,
                text, tokenize='unicode61')""",
            """CREATE TRIGGER speech_search_insert
            AFTER INSERT ON speech_segments BEGIN
                INSERT INTO speech_search(transcript_id, segment_index, text)
                VALUES (new.transcript_id, new.segment_index, new.text);
            END""",
            """CREATE TRIGGER speech_search_delete
            AFTER DELETE ON speech_segments BEGIN
                DELETE FROM speech_search
                WHERE transcript_id=old.transcript_id
                  AND segment_index=old.segment_index;
            END""",
            """CREATE TRIGGER speech_search_update
            AFTER UPDATE OF transcript_id, segment_index, text
            ON speech_segments BEGIN
                DELETE FROM speech_search
                WHERE transcript_id=old.transcript_id
                  AND segment_index=old.segment_index;
                INSERT INTO speech_search(transcript_id, segment_index, text)
                VALUES (new.transcript_id, new.segment_index, new.text);
            END""",
            """INSERT INTO speech_search(transcript_id, segment_index, text)
               SELECT transcript_id, segment_index, text
               FROM speech_segments""",
        ),
        tables=("speech_search",),
    ),
    # File locations and cheap inventory metadata, independent of scene analyses.
    7: Migration(
        statements=(
            """CREATE TABLE media_files(
                path TEXT PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES sources(source_id),
                signature_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL)""",
        ),
        tables=("media_files",),
    ),
    8: Migration(
        statements=(
            """CREATE TABLE indexing_jobs(
                job_id INTEGER PRIMARY KEY,
                source_id TEXT NOT NULL REFERENCES sources(source_id),
                analysis_version TEXT NOT NULL,
                path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','running','succeeded','failed')),
                attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts>=0),
                error TEXT,
                analysis_id TEXT REFERENCES analyses(analysis_id),
                shot_count INTEGER,
                started_at TEXT,
                finished_at TEXT,
                UNIQUE(source_id,analysis_version),
                CHECK(status<>'failed' OR error IS NOT NULL),
                CHECK(status<>'succeeded' OR (analysis_id IS NOT NULL AND shot_count>0)))""",
            "CREATE INDEX indexing_pending ON indexing_jobs(analysis_version,status,job_id)",
            "CREATE INDEX media_content_locations ON media_files(source_id,path)",
        ),
        tables=("indexing_jobs",),
    ),
    9: Migration(
        statements=(
            "ALTER TABLE indexing_jobs ADD COLUMN last_dispatch INTEGER NOT NULL DEFAULT 0",
            """CREATE TABLE window_manifests(
                job_id INTEGER PRIMARY KEY REFERENCES indexing_jobs(job_id),
                signature_json TEXT NOT NULL,frame_count INTEGER NOT NULL CHECK(frame_count>0),
                fps REAL NOT NULL CHECK(fps>0),window_frames INTEGER NOT NULL CHECK(window_frames>0),
                recipe_json TEXT NOT NULL)""",
            """CREATE TABLE window_tasks(
                window_id INTEGER PRIMARY KEY,job_id INTEGER NOT NULL REFERENCES indexing_jobs(job_id),
                start_frame INTEGER NOT NULL CHECK(start_frame>=0),end_frame INTEGER NOT NULL CHECK(end_frame>start_frame),
                status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','running','succeeded','failed')),
                attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts>=0),error TEXT,result_json TEXT,
                UNIQUE(job_id,start_frame),CHECK(status<>'failed' OR error IS NOT NULL),
                CHECK(status<>'succeeded' OR result_json IS NOT NULL))""",
            "CREATE INDEX window_pending ON window_tasks(status,job_id,start_frame)",
        ),
        tables=("window_manifests", "window_tasks"),
    ),
}


def _schema_version(connection):
    """Read a supported version and verify its expected tables without writing."""
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if version < 0 or version > max(MIGRATIONS) or version == 0 and tables:
        raise ValueError("Unsupported catalog database version")
    required = {
        table for number, migration in MIGRATIONS.items() if number <= version for table in migration.tables
    }
    if not required <= tables:
        raise ValueError("Database is missing required catalog tables")
    return version


def migrate(connection):
    """Upgrade missing library versions atomically; reject unsupported schemas."""
    if connection.in_transaction:
        raise ValueError("Finish the current transaction before migrating")
    connection.execute("PRAGMA foreign_keys=ON")
    if connection.execute("PRAGMA user_version").fetchone()[0] == max(MIGRATIONS):
        _schema_version(connection)
        return
    # Another process may be creating the catalog now, so check an older version only under the lock.
    connection.execute("BEGIN IMMEDIATE")
    try:
        version = _schema_version(connection)
        for target in range(version + 1, max(MIGRATIONS) + 1):
            migration = MIGRATIONS[target]
            for statement in migration.statements:
                connection.execute(statement)
            if migration.after is not None:
                migration.after(connection)
            connection.execute(f"PRAGMA user_version={target}")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
