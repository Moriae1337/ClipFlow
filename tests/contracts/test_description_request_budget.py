"""Concurrent preparation reserves the shared dispatch ledger atomically."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

from tests.helpers.catalog_fixtures import library as library
from tests.e2e.test_catalog_edit import setup as setup
from tests.integration.mcp.test_mcp_bridge import Answer

from clipflow.application import generate
from clipflow.catalog import SourceCatalog
from clipflow.contracts.inference import ModelRequest


def test_parallel_preparation_cannot_exceed_the_shared_request_budget(setup, monkeypatch):
    _, options, _ = setup
    with SourceCatalog(options["catalog_path"]) as catalog:
        catalog.connection.execute("DELETE FROM shot_descriptions")
        catalog.connection.commit()
    barrier = Barrier(3, timeout=3)
    lock = Lock()
    calls = []

    class Parallel:
        name, model = "offline", "budget"
        supports_concurrent_requests = True

        def generate(self, request):
            with lock:
                calls.append(request)
            barrier.wait()
            return '{"scene":0}'

    def describe(source, database, provider, **kwargs):
        assert kwargs["workers"] == 4
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(provider.generate, ModelRequest("Choose", {}, [], Answer))
                       for _ in range(4)]
            errors = []
            for future in futures:
                try:
                    future.result(timeout=4)
                except Exception as error:
                    errors.append(error)
        assert len(errors) == 1
        raise errors[0]

    monkeypatch.setattr(generate, "describe_source", describe)
    arguments = {key: value for key, value in options.items() if key != "chapter_count"}
    result = generate.generate_edit(
        **arguments, provider=Parallel(), max_model_dispatches=3, description_workers=4
    )
    assert result["status"] == "budget_exhausted"
    assert result["model_dispatches"] == len(calls) == 3
    ledger = json.loads((options["output_path"].with_suffix(".catalog-job") / "preparation.json").read_text())
    assert len(ledger["attempts"]) == 3
