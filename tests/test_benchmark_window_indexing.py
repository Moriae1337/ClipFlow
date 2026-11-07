"""The batch benchmark must validate correctness and refuse destructive reruns."""

import json

import pytest


def test_batch_benchmark_runs_real_indexing_and_verifies_equal_results(tmp_path, monkeypatch):
    from tools import benchmark_window_indexing as module

    monkeypatch.setattr(module, "DURATIONS", (2, 2, 2))
    output = tmp_path / "benchmark"
    result = module.benchmark(output, repeats=1)
    assert result["results_identical"] is True
    assert result["model_calls"] == 0
    assert len(result["runs"]) == 4
    assert {run["workers"] for run in result["runs"]} == {1, 4}
    assert {run["decoder_policy"] for run in result["runs"]} == {"legacy_auto", "bounded_one"}
    assert len({run["analysis_digest"] for run in result["runs"]}) == 1
    assert all(run["sources_succeeded"] == 3 for run in result["runs"])
    assert all(len(run["source_completion_seconds"]) == 3 for run in result["runs"])
    assert json.loads((output / "benchmark.json").read_text(encoding="utf-8"))["results_identical"]
    assert "OpenCV" in (output / "review.html").read_text(encoding="utf-8")
    original = (output / "benchmark.json").read_bytes()
    with pytest.raises(FileExistsError):
        module.benchmark(output, repeats=1)
    assert (output / "benchmark.json").read_bytes() == original


def test_invalid_repeat_budget_creates_no_output(tmp_path):
    from tools.benchmark_window_indexing import benchmark

    for repeats in (0, 6, True):
        output = tmp_path / str(repeats)
        with pytest.raises(ValueError):
            benchmark(output, repeats=repeats)
        assert not output.exists()
