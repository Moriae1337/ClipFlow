"""Offline source indexing composes cache reuse and explicit motion capture."""

import json

import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.interfaces.commands import sources as source_commands


def test_index_rejects_legacy_cache_then_reuses_durable_catalog(tmp_path, monkeypatch, capsys):
    from clipflow.application.sources import indexing as module
    from clipflow.contracts.source_analysis import MotionProfile, MotionSample, SourceAnalysis
    from clipflow.interfaces import cli

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=2)

    class Cache:
        def peek_candidates_for(self, path, asset_id):
            pytest.fail("Legacy cache cannot prove full content identity")

    calls = []
    monkeypatch.setattr("clipflow.infrastructure.cache.VideoAnalysisCache", lambda *args: Cache())
    profile = MotionProfile(0, 2, 30, (MotionSample(.5, .2),), True)
    monkeypatch.setattr(module, "extract_source_analysis", lambda *args, **kwargs:
                        calls.append(True) or SourceAnalysis([candidate], [profile], complete=True))
    path = tmp_path / "library" / "catalog.sqlite3"
    for origin in ("analysis", "catalog"):
        assert cli.main(["index-source", "--video", str(source), "--catalog", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["indexing_origin"] == origin
    assert calls == [True]


def test_explicit_motion_backfill_runs_once_and_persists(tmp_path, monkeypatch):
    from clipflow.application.sources import indexing as module
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.source_analysis import MotionProfile, MotionSample, SourceAnalysis

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=2)
    profile = MotionProfile(0, 2, 30, (MotionSample(.5, .2),), True)
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        catalog.import_source(source, [candidate], analysis_version=module.SOURCE_ANALYSIS_VERSION)
    calls = []
    monkeypatch.setattr(module, "extract_source_analysis", lambda *args, **kwargs:
                        calls.append(True) or SourceAnalysis([candidate], [profile], complete=True))
    result = module.index_source(source, path, measure_motion=True)
    repeated = module.index_source(source, path, measure_motion=True)
    assert calls == [True]
    assert result["shots"][0]["motion_profile"]["samples"] == [{"time": .5, "score": .2}]
    assert repeated["indexing_origin"] == "catalog"


def test_source_changed_during_analysis_is_not_published(tmp_path, monkeypatch):
    from clipflow.application.sources import indexing as module
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.source_analysis import SourceAnalysis

    source = tmp_path / "source.mp4"
    source.write_bytes(b"before")
    digest = fingerprint_source(source)

    def analyze(*args, **kwargs):
        source.write_bytes(b"after!")
        return SourceAnalysis([CandidateSegment(asset_id="source", file_path=str(source),
                              source_start=0, source_end=2)], [], complete=False)

    monkeypatch.setattr(module, "extract_source_analysis", analyze)
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="changed"):
        module.index_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_analysis(digest, module.SOURCE_ANALYSIS_VERSION) is None


def test_index_cli_routes_and_reports_summary(tmp_path, monkeypatch, capsys):
    from clipflow.interfaces import cli

    source, database = tmp_path / "source.mp4", tmp_path / "library.sqlite3"
    received = []
    result = {"source_id": "id", "analysis_id": "analysis", "indexing_origin": "cache",
              "shots": [{"motion_profile": None}]}
    monkeypatch.setattr(source_commands, "index_source", lambda *args, **kwargs: received.append((args, kwargs)) or result)
    assert cli.main(["index-source", "--video", str(source), "--catalog", str(database),
                     "--measure-motion"]) == 0
    assert received[0][0] == (source, database)
    assert received[0][1]["measure_motion"] is True
    payload = json.loads(capsys.readouterr().out)
    assert payload["candidates"] == 1
    assert payload["motion_profiles"] == 0


def test_catalog_destination_cannot_be_source(tmp_path):
    from clipflow.application.sources.indexing import index_source

    source = tmp_path / "source.mp4"
    source.write_bytes(b"keep original")
    with pytest.raises(ValueError, match="source"):
        index_source(source, source)
    assert source.read_bytes() == b"keep original"


def test_truncated_detector_cannot_publish_even_with_complete_shot(tmp_path, monkeypatch):
    from clipflow.application.sources import indexing as module
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.source_analysis import MotionProfile, SourceAnalysis

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=1)
    profile = MotionProfile(0, 1, 30, (), True)
    monkeypatch.setattr(module, "extract_source_analysis", lambda *args, **kwargs:
                        SourceAnalysis([candidate], [profile], complete=False))
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="Incomplete"):
        module.index_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_analysis(fingerprint_source(source), module.SOURCE_ANALYSIS_VERSION) is None
