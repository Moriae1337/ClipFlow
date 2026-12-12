"""Parallel provider calls preserve coordinator-owned catalog writes."""

import json
from threading import Barrier, Lock, get_ident

import pytest
from tests.integration.sources.test_source_descriptions import Provider
from tests.integration.sources.test_source_descriptions import setup as setup

from clipflow.catalog import SourceCatalog


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_description_calls_overlap_without_sharing_catalog_writes(setup, monkeypatch, workers):
    module, source, database = setup
    coordinator = get_ident()
    barrier = Barrier(workers, timeout=3)
    owners = set()
    lock = Lock()
    original_finish = SourceCatalog.finish_description

    def finish(self, *args, **kwargs):
        assert get_ident() == coordinator
        return original_finish(self, *args, **kwargs)

    monkeypatch.setattr(SourceCatalog, "finish_description", finish)

    class Parallel(Provider):
        supports_concurrent_requests = True

        def generate(self, request):
            with lock:
                owners.add(get_ident())
            barrier.wait()
            return super().generate(request)

    result = module.describe_source(source, database, Parallel(), limit=4, batch_size=1, workers=workers)
    assert result["ready"] == 4
    assert len(owners) == workers
    assert (coordinator in owners) == (workers == 1)
    with SourceCatalog(database) as catalog:
        descriptions = [json.loads(row[0]) for row in catalog.connection.execute(
            "SELECT description_json FROM shot_descriptions WHERE status='ready'"
        )]
    assert len(descriptions) == 4
    assert all(d["subject"] == "A person <script>" for d in descriptions)


def test_failed_wave_retains_successful_sibling_and_stops_new_waves(setup):
    module, source, database = setup
    barrier = Barrier(2, timeout=3)
    called = []

    class Parallel(Provider):
        supports_concurrent_requests = True

        def generate(self, request):
            start = request.storyboard["scenes"][0]["sample_times"][0]
            called.append(start)
            barrier.wait()
            if start > 1:
                raise RuntimeError("second batch failed")
            return super().generate(request)

    with pytest.raises(RuntimeError, match="second batch failed"):
        module.describe_source(source, database, Parallel(), limit=4, batch_size=1, workers=2)
    assert len(called) == 2
    with SourceCatalog(database) as catalog:
        states = [row[0] for row in catalog.connection.execute("SELECT status FROM shot_descriptions")]
    assert states.count("ready") == 1
    assert states.count("failed") == 1


def test_provider_without_concurrency_support_runs_on_coordinator(setup):
    module, source, database = setup
    coordinator = get_ident()

    class Serial(Provider):
        def generate(self, request):
            assert get_ident() == coordinator
            return super().generate(request)

    result = module.describe_source(source, database, Serial(), limit=4, batch_size=1, workers=4)
    assert result["ready"] == 4
