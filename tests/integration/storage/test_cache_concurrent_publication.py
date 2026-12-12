"""Concurrent feature writes retain atomic entries and serialize budget pruning."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from clipflow.infrastructure.cache_store import DiskCacheStore


def test_publication_and_pruning_are_one_critical_section(monkeypatch, tmp_path):
    store = DiskCacheStore(tmp_path, max_bytes=100)
    pruning, release, second_attempted, second_pruning = Event(), Event(), Event(), Event()
    original_prune = store.prune
    calls = []
    def prune():
        calls.append(1)
        if len(calls) == 1:
            pruning.set()
            assert release.wait(5)
        else:
            second_pruning.set()
        original_prune()
    monkeypatch.setattr(store, "prune", prune)
    def second():
        second_attempted.set()
        store.write_entry("speech", "second", "json", b"b" * 60)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(store.write_entry, "candidates", "first", "json", b"a" * 60)
        assert pruning.wait(5)
        other = pool.submit(second)
        assert second_attempted.wait(5)
        overlapped = second_pruning.wait(.2)
        release.set()
        first.result(timeout=5)
        other.result(timeout=5)
    assert not overlapped, "another entry was published/pruned during an active prune"
    assert store.size_bytes() <= 100
    assert not list(tmp_path.glob("*.tmp"))
