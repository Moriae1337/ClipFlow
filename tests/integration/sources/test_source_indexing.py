"""Offline source indexing reuses any complete catalog analysis and cuts new sources by windows."""


import pytest

from clipflow.core.contracts.media import CandidateSegment


def test_existing_legacy_analysis_is_reused_without_decoding(tmp_path, monkeypatch):
    from clipflow.source import preparation as module
    from clipflow.source.catalog.catalog_store import SourceCatalog

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=2)
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        before = catalog.import_source(source, [candidate], analysis_version=module.SOURCE_ANALYSIS_VERSION)
    monkeypatch.setattr(module, "analyze_source_any_rate", lambda *a, **kw: pytest.fail("Source re-cut"))
    result = module.index_source(source, path)
    assert result["indexing_origin"] == "catalog"
    assert result["analysis_id"] == before["analysis_id"]
    assert [s["shot_id"] for s in result["shots"]] == [s["shot_id"] for s in before["shots"]]


def test_source_changed_during_analysis_is_not_published(tmp_path, monkeypatch):
    from clipflow.core.contracts.media import SourceAnalysis
    from clipflow.source import preparation as module
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    source = tmp_path / "source.mp4"
    source.write_bytes(b"before")
    digest = fingerprint_source(source)

    def analyze(*args, **kwargs):
        source.write_bytes(b"after!")
        return SourceAnalysis([CandidateSegment(asset_id="source", file_path=str(source),
                              source_start=0, source_end=2)], [], complete=False)

    monkeypatch.setattr(module, "probe_video", lambda path: {"duration_seconds": 2.0})
    monkeypatch.setattr(module, "analyze_source_any_rate", analyze)
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="changed"):
        module.index_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_source_analysis(digest, module.SOURCE_ANALYSIS_VERSION) is None


def test_catalog_destination_cannot_be_source(tmp_path):
    from clipflow.source.preparation import index_source

    source = tmp_path / "source.mp4"
    source.write_bytes(b"keep original")
    with pytest.raises(ValueError, match="source"):
        index_source(source, source)
    assert source.read_bytes() == b"keep original"


def test_truncated_detector_cannot_publish_even_with_complete_shot(tmp_path, monkeypatch):
    from clipflow.core.contracts.media import SourceAnalysis, SourceMotionProfile
    from clipflow.source import preparation as module
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.catalog.catalog_store import SourceCatalog

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=1)
    profile = SourceMotionProfile(0, 1, 30, (), True)
    monkeypatch.setattr(module, "probe_video", lambda path: {"duration_seconds": 1.0})
    monkeypatch.setattr(module, "analyze_source_any_rate", lambda *args, **kwargs:
                        SourceAnalysis([candidate], [profile], complete=False))
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="Incomplete"):
        module.index_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_source_analysis(fingerprint_source(source), module.SOURCE_ANALYSIS_VERSION) is None
