"""Durable source identities and atomic candidate publication."""

import sqlite3

import pytest

from clipflow.core.contracts.media import WINDOW_ANALYSIS_ALGORITHM, CandidateSegment
from clipflow.source.catalog.catalog_store import LEGACY_ANALYSIS_VERSION, SourceCatalog


def candidate(path, start=0.0, end=2.0):
    return CandidateSegment(asset_id="temporary-id", file_path=str(path),
                            source_start=start, source_end=end, motion_score=.3,
                            quality_score=.7, peak_motion_time=(start + end) / 2)


def test_catalog_survives_reopen_and_reordered_import(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source bytes")
    path = tmp_path / "library" / "catalog.sqlite3"
    rows = [candidate(source), candidate(source, 2, 4)]
    with SourceCatalog(path) as catalog:
        source_id = catalog.import_source(source, rows, analysis_version="test-v1")
        first = catalog.get_analysis(source_id, "test-v1")
        source_id = catalog.import_source(source, rows[::-1], analysis_version="test-v1")
        second = catalog.get_analysis(source_id, "test-v1")
    with SourceCatalog(path) as catalog:
        restored = catalog.get_analysis(first["source_id"], "test-v1")
    assert restored == second == first
    assert len({shot["shot_id"] for shot in first["shots"]}) == 2
    assert [shot["candidate"]["source_start"] for shot in first["shots"]] == [0, 2]
    assert all(shot["motion_profile"] is None for shot in first["shots"])


def test_relocated_content_keeps_ids_changed_content_does_not(tmp_path):
    original, moved = tmp_path / "original.mp4", tmp_path / "moved.mp4"
    original.write_bytes(b"same bytes")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        source_id = catalog.import_source(original, [candidate(original)], analysis_version="v1")
        first = catalog.get_analysis(source_id, "v1")
        original.rename(moved)
        source_id = catalog.import_source(moved, [candidate(moved)], analysis_version="v1")
        relocated = catalog.get_analysis(source_id, "v1")
        assert first["source_id"] == relocated["source_id"]
        assert first["shots"][0]["shot_id"] == relocated["shots"][0]["shot_id"]
        assert relocated["shots"][0]["candidate"]["file_path"] == str(moved.resolve())
        moved.write_bytes(b"new bytes!")
        changed = catalog.import_source(moved, [candidate(moved)], analysis_version="v1")
        assert changed != first["source_id"]
        assert catalog.get_analysis(first["source_id"], "v1")["shots"]


def test_partial_or_duplicate_reimport_preserves_existing_snapshot(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        rows = [candidate(source), candidate(source, 2, 4)]
        source_id = catalog.import_source(source, rows, analysis_version="v1")
        first = catalog.get_analysis(source_id, "v1")
        for invalid in ([rows[0]], [rows[0], rows[0]], []):
            with pytest.raises(ValueError):
                catalog.import_source(source, invalid, analysis_version="v1")
            assert catalog.get_analysis(first["source_id"], "v1") == first
        source_id = catalog.import_source(source, [rows[0]], analysis_version="v2")
        other = catalog.get_analysis(source_id, "v2")
        assert other["analysis_id"] != first["analysis_id"]


def test_source_mutation_or_foreign_candidates_cannot_publish(tmp_path):
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    source = tmp_path / "source.mp4"
    source.write_bytes(b"before")
    digest = fingerprint_source(source)
    source.write_bytes(b"after!")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        with pytest.raises(ValueError, match="changed"):
            catalog.import_source(source, [candidate(source)], analysis_version="v1",
                                  expected_digest=digest)
        with pytest.raises(ValueError, match="source"):
            catalog.import_source(source, [candidate(tmp_path / "other.mp4")], analysis_version="v1")
        assert catalog.get_analysis(digest, "v1") is None


def test_unknown_database_is_not_modified(tmp_path):
    path = tmp_path / "future.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version=99")
        connection.execute("CREATE TABLE precious(value TEXT)")
        connection.execute("INSERT INTO precious VALUES ('keep')")
    with pytest.raises(ValueError, match="version"):
        SourceCatalog(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT value FROM precious").fetchone() == ("keep",)
        assert connection.execute("PRAGMA user_version").fetchone() == (99,)


def test_database_failure_rolls_back_entire_import(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        source_id = catalog.import_source(source, [candidate(source)], analysis_version="v1")
        first = catalog.get_analysis(source_id, "v1")
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TRIGGER fail_shot BEFORE INSERT ON shots BEGIN "
                               "SELECT RAISE(ABORT, 'simulated disk failure'); END")
        with pytest.raises(sqlite3.IntegrityError):
            catalog.import_source(source, [candidate(source, 2, 4)], analysis_version="v2")
        assert catalog.get_analysis(first["source_id"], "v1") == first
        assert catalog.get_analysis(first["source_id"], "v2") is None


def test_timing_can_skip_motion_samples_without_losing_shot_metadata(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    profile = dict(source_start=0, source_end=2, complete=True, method="test", fps=30, samples=[dict(time=.5, score=.2)])
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        source_id = catalog.import_source(source, [candidate(source)], analysis_version="v1", motion_profiles=[profile])
        summary, = catalog.get_analysis(source_id, "v1", include_motion=False)["shots"]
        full, = catalog.get_analysis(source_id, "v1")["shots"]
        assert full["motion_profile"] == profile
        assert summary == dict(full, motion_profile=None)


@pytest.mark.parametrize("samples", [
        [{"time": .5, "score": float("nan")}],
        [{"time": .5, "score": 2}],
        [{"time": 3, "score": .2}],
        [{"time": 1, "score": .2}, {"time": .5, "score": .2}],
    ])
def test_invalid_motion_cannot_replace_published_evidence(tmp_path, samples):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        source_id = catalog.import_source(source, [candidate(source)], analysis_version="v1")
        first = catalog.get_analysis(source_id, "v1")
        profile = {"source_start": 0, "source_end": 2, "complete": True,
                   "method": "test-v1", "fps": 30, "samples": samples}
        with pytest.raises(ValueError):
            catalog.import_source(source, [candidate(source)], analysis_version="v1", motion_profiles=[profile])
        assert catalog.get_analysis(first["source_id"], "v1") == first


def test_default_analysis_prefers_legacy_then_published_job_then_direct_import(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    rows = [candidate(source), candidate(source, 2, 4)]
    direct, job = (f"{WINDOW_ANALYSIS_ALGORITHM}-{suffix}" for suffix in ("direct", "job"))
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        source_id = catalog.import_source(source, rows, analysis_version=direct)
        catalog.import_source(source, rows[:1], analysis_version=job)
        assert catalog.shot_count(source_id) == 2
        published = catalog.get_analysis(source_id, job)
        with catalog.connection as db:
            cursor = db.execute(
                """INSERT INTO indexing_jobs(source_id, analysis_version, path, status, analysis_id, shot_count)
                   VALUES (?, ?, ?, 'succeeded', ?, 1)""",
                (source_id, job, str(source), published["analysis_id"]),
            )
            db.execute("INSERT INTO window_manifests VALUES (?, '{}', 60, 30, 30, '{}')", (cursor.lastrowid,))
        assert catalog.get_analysis(source_id) == published
        assert catalog.shot_count(source_id) == 1
        catalog.import_source(source, rows, analysis_version=LEGACY_ANALYSIS_VERSION)
        assert catalog.get_analysis(source_id)["analysis_version"] == LEGACY_ANALYSIS_VERSION
        assert catalog.shot_count(source_id) == 2
