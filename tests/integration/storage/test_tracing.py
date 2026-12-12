import json

import pytest

from clipflow.tracing import span, trace_run, traced


def test_trace_writes_nested_spans(tmp_path):
    @traced("child")
    def child():
        return "done"

    with trace_run("test") as trace:
        with span("parent"):
            assert child() == "done"
        path = trace.write(tmp_path / "trace.json")

    payload = json.loads(path.read_text())
    assert payload["run_name"] == "test"
    assert payload["total_duration_ms"] >= 0
    assert [(item["name"], item["depth"]) for item in payload["spans"]] == [("parent", 0), ("child", 1)]


def test_trace_marks_failed_span():
    with trace_run("test") as trace:
        with pytest.raises(ValueError):
            with span("failure"):
                raise ValueError("broken")

    assert trace.spans[0].status == "error"
    assert "ValueError: broken" == trace.spans[0].error


def test_worker_siblings_keep_run_parent_and_own_attributes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from clipflow.tracing import annotate_trace, submit_with_trace

    started_a, started_b, release_b = Event(), Event(), Event()

    def first():
        with span("first"):
            started_a.set()
            assert started_b.wait(5)
            annotate_trace(tag="first")

    def second():
        assert started_a.wait(5)
        with span("second"):
            started_b.set()
            assert release_b.wait(5)
            annotate_trace(tag="second")

    with trace_run("siblings") as trace, ThreadPoolExecutor(max_workers=2) as pool:
        with span("parent"):
            a = submit_with_trace(pool, first)
            b = submit_with_trace(pool, second)
            try:
                a.result(timeout=5)
                annotate_trace(tag="parent")
            finally:
                release_b.set()
            b.result(timeout=5)
        # A reused executor thread must not retain the previous run context.
        assert pool.submit(lambda: __import__("clipflow.tracing", fromlist=["_current_trace"])._current_trace.get()).result() is None
    trace.write(tmp_path / "trace.json")
    by_name = {item.name: item for item in trace.spans}
    assert {name: item.depth for name, item in by_name.items()} == {"parent": 0, "first": 1, "second": 1}
    assert {name: item.attributes for name, item in by_name.items()} == {
        "parent": {"tag": "parent"}, "first": {"tag": "first"}, "second": {"tag": "second"},
    }
    assert set(json.loads((tmp_path / "trace.json").read_text())["spans"][0]) == {
        "name", "started_at", "duration_ms", "depth", "status", "error", "attributes",
    }


def test_worker_warnings_and_usage_belong_to_their_active_spans(tmp_path):
    import logging
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from clipflow.tracing import annotate_trace, submit_with_trace

    barrier = Barrier(2)

    def request(tokens, fails):
        with span("provider.request"):
            annotate_trace(input_tokens=tokens, worker=tokens)
            barrier.wait(timeout=5)
            logging.warning("worker %s warning", tokens)
            if fails:
                raise ValueError("worker failure")

    with trace_run("usage") as trace, ThreadPoolExecutor(max_workers=2) as pool:
        good = submit_with_trace(pool, request, 7, False)
        bad = submit_with_trace(pool, request, 11, True)
        good.result(timeout=5)
        with pytest.raises(ValueError, match="worker failure"):
            bad.result(timeout=5)
        with span("after"):
            annotate_trace(restored=True)
    payload = json.loads(trace.write(tmp_path / "usage.json").read_text())
    assert payload["summary"]["provider_attempts"] == 2
    assert payload["summary"]["provider_failed_attempts"] == 1
    assert payload["summary"]["usage"] == {"input_tokens": 18}
    assert trace.warning_count == 2
    assert [event["span"] for event in trace.events] == ["provider.request"] * 2
    assert trace.spans[-1].depth == 0
    assert trace.spans[-1].attributes == {"restored": True}
