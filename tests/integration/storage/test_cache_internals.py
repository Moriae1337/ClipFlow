"""Storage responsibilities are reusable without any media libraries."""

import subprocess
import sys

import pytest


def test_disk_store_import_is_independent_of_media_analysis():
    result = subprocess.run([sys.executable, "-c", """
import sys
from clipflow.infrastructure.cache_store import DiskCacheStore
assert not any(name in sys.modules for name in ('cv2','librosa','clipflow.scenes','pydantic'))
"""], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_analysis_cache_keeps_shared_storage_contract(tmp_path):
    from clipflow.infrastructure.cache import VideoAnalysisCache
    from clipflow.infrastructure.cache_store import DiskCacheStore

    cache = VideoAnalysisCache(tmp_path)
    assert isinstance(cache, DiskCacheStore)
    cache.write_entry("speech", "key", "json", b'{"segments":[]}')
    assert DiskCacheStore(tmp_path).read_entry("speech", "key", "json") == b'{"segments":[]}'
    assert cache.directory == tmp_path
    assert cache.max_bytes == 1024 * 1024 * 1024


def test_failed_atomic_replacement_retains_old_entry_and_cleans_temporary(monkeypatch, tmp_path):
    from clipflow.infrastructure import cache_store

    store = cache_store.DiskCacheStore(tmp_path)
    store.write_entry("speech", "key", "json", b"accepted")

    def fail_replace(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(cache_store.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        store.write_entry("speech", "key", "json", b"replacement")
    assert store.read_entry("speech", "key", "json") == b"accepted"
    assert list(tmp_path.glob("cf-tmp-*.tmp")) == []


def test_cached_candidates_keep_key_and_remap_identity_without_extraction(monkeypatch, tmp_path):
    from clipflow.contracts.media import CandidateSegment
    from clipflow.infrastructure import cache

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source fingerprint fixture")
    calls = []

    def extract(path, asset_id, target_segment_dur, proxy_dir):
        calls.append(path)
        return [CandidateSegment(asset_id=asset_id, file_path=path, source_start=1, source_end=4)]

    monkeypatch.setattr(cache, "_extract_windowed_candidates", extract)
    store = cache.VideoAnalysisCache(tmp_path / "cache")
    first = store.candidates_for(source, "first")
    original_filename = next(store.directory.glob("cf-candidates-*.json")).name
    second = cache.VideoAnalysisCache(store.directory).candidates_for(source, "second")
    assert len(calls) == 1
    assert first[0].source_start == second[0].source_start == 1
    assert second[0].asset_id == "second"
    assert second[0].file_path == str(source.resolve())
    assert next(store.directory.glob("cf-candidates-*.json")).name == original_filename
