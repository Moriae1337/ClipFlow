"""Bound independent description calls while preserving ordered cache publication."""

import json
import time
from threading import Event, Lock, get_ident
from concurrent.futures import ThreadPoolExecutor

import pytest

from clipflow.scenes import vlm as descriptions
from clipflow.application.model_recording import ModelRecording
from test_description_stages import Cache, Provider, inputs, observed



def submit_seen(model, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    pending = model.pending(request_id)
    for card in (pending or {}).get("scene_cards", []):
        model.card(request_id, card["scene_id"])
    return model.submit(request_id, response)

@pytest.mark.parametrize("workers", [None, 2])
def test_batches_overlap_and_cache_publication_remains_on_coordinator(workers):
    first_started, second_done = Event(), Event()
    caller = get_ident()
    events = []
    class OrderedCache(Cache):
        def write_description(self, key, value):
            assert get_ident() == caller
            super().write_description(key, value)
    class ConcurrentProvider(Provider):
        supports_concurrent_requests = True
        def generate(self, request):
            index = request.scene_cards[0].candidate_index
            assert get_ident() != caller
            if index == 0:
                first_started.set()
                assert second_done.wait(5), "description batches did not overlap"
            elif index == 1:
                assert first_started.wait(5)
                second_done.set()
            return super().generate(request)
    cache = OrderedCache(events)
    provider = ConcurrentProvider(events)
    result = descriptions.SceneDescriber(provider, batch_size=1, cache=cache, workers=workers).describe(*inputs())
    assert [item.scene_id for item in result] == [0, 1, 2]
    assert [value["subject"] for value in cache.values.values()] == ["Bird"] * 3
    keys = [event[1] for event in events if event[0] == "read"]
    assert [event[1] for event in events if event[0] == "write"] == keys


def test_failed_later_batch_stops_refill_and_preserves_earlier_failure():
    second_failed, cleaned = Event(), Event()
    primary = ValueError("first batch failed")
    called = []
    class FailingProvider(Provider):
        supports_concurrent_requests = True
        def generate(self, request):
            index = request.scene_cards[0].candidate_index
            called.append(index)
            if index == 0:
                assert second_failed.wait(5)
                raise primary
            try:
                raise RuntimeError("later batch failed first")
            finally:
                second_failed.set()
                cleaned.set()
    cache = Cache([])
    with pytest.raises(ValueError) as raised:
        descriptions.SceneDescriber(FailingProvider([]), batch_size=1, cache=cache, workers=2).describe(*inputs())
    assert raised.value is primary and cleaned.is_set()
    assert set(called) == {0, 1} and cache.values == {}


@pytest.mark.parametrize("capability,workers", [(False, 4), (None, None), (True, 1)])
def test_serial_providers_or_one_worker_do_not_create_pool(monkeypatch, capability, workers):
    provider = Provider([])
    if capability is not None:
        provider.supports_concurrent_requests = capability
    monkeypatch.setattr(descriptions, "ThreadPoolExecutor", lambda *args, **kwargs: pytest.fail("unexpected pool"), raising=False)
    result = descriptions.SceneDescriber(provider, batch_size=1, workers=workers).describe(*inputs())
    assert [item.scene_id for item in result] == [0, 1, 2]


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, "auto"])
def test_invalid_description_workers_fail_before_cache_or_model_access(workers):
    with pytest.raises(ValueError, match="description_workers"):
        descriptions.SceneDescriber(Provider([]), workers=workers)


def test_recorded_parallel_batches_replay_serially_and_in_parallel_without_model_calls(tmp_path):
    first_started, second_done = Event(), Event()
    class ConcurrentProvider(Provider):
        supports_concurrent_requests = True
        def generate(self, request, repair_hint=None):
            index = request.scene_cards[0].candidate_index
            if index == 0:
                first_started.set()
                assert second_done.wait(5), "recording serialized provider calls"
            elif index == 1:
                assert first_started.wait(5)
                second_done.set()
            return super().generate(request)
    recorder = ModelRecording(ConcurrentProvider([]), tmp_path / "recording")
    fresh = descriptions.SceneDescriber(recorder, batch_size=1, workers=2).describe(*inputs())
    records = sorted(recorder.directory.glob("*.json"))
    assert len(records) == 3 and len({path.name.split("-")[0] for path in records}) == 3
    class Offline(ConcurrentProvider):
        def generate(self, *args, **kwargs):
            pytest.fail("replay invoked model")
    for workers in (1, 3):
        replay = ModelRecording(Offline([]), recorder.directory, replay=True)
        assert descriptions.SceneDescriber(replay, batch_size=1, workers=workers).describe(*inputs()) == fresh


def test_concurrent_replay_of_identical_requests_consumes_each_answer_once(tmp_path):
    from test_model_recording import Provider as ModelProvider, request
    provider = ModelProvider(['"first"', '"second"'])
    recorder = ModelRecording(provider, tmp_path / "recording")
    recorder.generate(request())
    recorder.generate(request())
    replay = ModelRecording(ModelProvider(), recorder.directory, replay=True)
    second_get = Event()
    calls_lock = Lock()
    class SlowCursor(dict):
        calls = 0
        def get(self, key, default=None):
            with calls_lock:
                self.calls += 1
                first = self.calls == 1
                value = super().get(key, default)
            if first:
                second_get.wait(.1)
            else:
                second_get.set()
            return value
    replay._replayed = SlowCursor()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: replay.generate(request()), range(2)))
    assert sorted(results) == ['"first"', '"second"']




def test_later_failure_preserves_successful_prefix_without_starting_next_batch(monkeypatch):
    failed = Event()
    events, called = [], []
    original = descriptions.submit_with_trace
    def submit(executor, fn, batch):
        future = original(executor, fn, batch)
        if batch[0].candidate_index == 1:
            future.add_done_callback(lambda done: failed.set())
        return future
    class PartialProvider(Provider):
        supports_concurrent_requests = True
        def generate(self, request):
            index = request.scene_cards[0].candidate_index
            called.append(index)
            if index == 0:
                assert failed.wait(5)
                return super().generate(request)
            raise ValueError("second batch failed")
    monkeypatch.setattr(descriptions, "submit_with_trace", submit)
    cache = Cache(events)
    with pytest.raises(ValueError, match="second batch failed"):
        descriptions.SceneDescriber(PartialProvider(events), batch_size=1, cache=cache, workers=2).describe(*inputs())
    assert set(called) == {0, 1} and len(cache.values) == 1
    assert next(iter(cache.values.values()))["subject"] == "Bird"


def test_cache_publication_interrupt_joins_calls_without_publishing_later_batch():
    second_started, release, second_finished = Event(), Event(), Event()
    primary = KeyboardInterrupt("cancelled")
    class InterruptingCache(Cache):
        def write_description(self, key, value):
            release.set()
            raise primary
    class SlowProvider(Provider):
        supports_concurrent_requests = True
        def generate(self, request):
            index = request.scene_cards[0].candidate_index
            if index == 0:
                assert second_started.wait(5)
                return super().generate(request)
            try:
                second_started.set()
                assert release.wait(5)
                return super().generate(request)
            finally:
                second_finished.set()
    cache = InterruptingCache([])
    with pytest.raises(KeyboardInterrupt) as raised:
        descriptions.SceneDescriber(SlowProvider([]), batch_size=1, cache=cache, workers=2).describe(*inputs())
    assert raised.value is primary and second_finished.is_set() and cache.values == {}


def test_connected_model_remains_serial_through_recording_wrapper(monkeypatch, tmp_path):
    from clipflow.application.mcp.bridge import ConnectedModel
    bridge = ConnectedModel(model="offline", timeout_seconds=5)
    recorder = ModelRecording(bridge, tmp_path / "recording")
    monkeypatch.setattr(descriptions, "ThreadPoolExecutor", lambda *args, **kwargs: pytest.fail("MCP pool"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(descriptions.SceneDescriber(recorder, batch_size=1, workers=8).describe, *inputs())
        try:
            answered = set()
            deadline = time.monotonic() + 5
            while not future.done() and time.monotonic() < deadline:
                pending = bridge.pending()
                if pending and pending["request_id"] not in answered:
                    index = pending["storyboard"]["scenes"][0]["scene_id"]
                    submit_seen(bridge, pending["request_id"], json.dumps({"descriptions": [observed(index)]}))
                    answered.add(pending["request_id"])
                else:
                    time.sleep(.005)
            result = future.result(timeout=1)
        finally:
            bridge.cancel()
    assert len(answered) == 3 and [item.scene_id for item in result] == [0, 1, 2]








def test_builtin_http_adapters_overlap_independent_description_requests(monkeypatch):
    from clipflow.planning.adapters.openai import OpenAIDirectorProvider
    from clipflow.planning.adapters import openai
    from io import BytesIO
    first_started, second_done = Event(), Event()
    def http(request, timeout):
        payload = json.loads(request.data)
        labels = [part["text"] for part in payload["input"][0]["content"]
                  if part.get("type") == "input_text" and part["text"].startswith("SCENE_CARD")]
        index = int(labels[0].split("=")[1])
        if index == 0:
            first_started.set()
            assert second_done.wait(5)
        elif index == 1:
            assert first_started.wait(5)
            second_done.set()
        text = json.dumps({"descriptions": [observed(index)]})
        return BytesIO(json.dumps({"output_text": text}).encode())
    monkeypatch.setattr(openai, "urlopen", http)
    result = descriptions.SceneDescriber(OpenAIDirectorProvider(api_key="offline"), batch_size=1).describe(*inputs())
    assert [item.scene_id for item in result] == [0, 1, 2]


