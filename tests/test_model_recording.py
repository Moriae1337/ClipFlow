"""Fresh model choices remain stochastic while explicit replay stays offline."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from pydantic import BaseModel

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


class Choice(BaseModel):
    scene_id: int


class Provider:
    name, model, timeout_seconds = "offline", "test-model", 600

    def __init__(self, responses=None):
        self.responses = iter(responses or ['{"scene_id":1}', '{"scene_id":2}'])
        self.calls = 0

    def generate(self, request, repair_hint=None):
        self.calls += 1
        return next(self.responses)


def request():
    return ModelRequest("Choose a scene.", {"theme": "a threat", "duration": 20},
                        [SceneCard(0, b"frame", "image/jpeg")], Choice)


def test_fresh_calls_keep_distinct_choices_and_replay_each_without_api(tmp_path):
    from clipflow.application.model_recording import ModelRecording

    live = Provider()
    recorder = ModelRecording(live, tmp_path / "run")
    assert recorder.generate(request()) == '{"scene_id":1}'
    assert recorder.generate(request()) == '{"scene_id":2}'
    assert live.calls == 2

    offline = Provider([])
    replay = ModelRecording(offline, tmp_path / "run", replay=True)
    assert replay.generate(request()) == '{"scene_id":1}'
    assert replay.generate(request()) == '{"scene_id":2}'
    with pytest.raises(RuntimeError, match="replay|Replay"):
        replay.generate(request())
    assert offline.calls == 0


def test_each_fresh_run_ignores_existing_answers_and_never_overwrites_them(tmp_path):
    from clipflow.application.model_recording import ModelRecording

    first = ModelRecording(Provider(['"first"']), tmp_path / "first")
    first.generate(request())
    second = ModelRecording(Provider(['"new variant"']), tmp_path / "second")
    assert second.generate(request()) == '"new variant"'
    with pytest.raises(FileExistsError):
        ModelRecording(Provider(), tmp_path / "first")
    assert ModelRecording(Provider(), tmp_path / "first", replay=True).generate(request()) == '"first"'


@pytest.mark.parametrize("change", ["prompt", "payload", "image", "mime", "schema", "model", "provider", "repair"])
def test_changed_request_never_falls_back_to_a_paid_call(tmp_path, change):
    from clipflow.application.model_recording import ModelRecording

    ModelRecording(Provider(), tmp_path / "run").generate(request())
    provider = Provider()
    replay = ModelRecording(provider, tmp_path / "run", replay=True)
    changed = request()
    hint = None
    if change == "prompt":
        changed = replace(changed, system_prompt="Choose different scenes.")
    elif change == "payload":
        changed = replace(changed, storyboard={"theme": "a joke", "duration": 20})
    elif change == "image":
        changed = replace(changed, scene_cards=[SceneCard(0, b"different frame", "image/jpeg")])
    elif change == "mime":
        changed = replace(changed, scene_cards=[SceneCard(0, b"frame", "image/png")])
    elif change == "schema":
        class AnotherChoice(BaseModel):
            cue_id: str
        changed = replace(changed, response_schema=AnotherChoice)
    elif change == "model":
        provider.model = "new-model"
    elif change == "provider":
        provider.name = "another-provider"
    else:
        hint = "Repair the choice."
    with pytest.raises(RuntimeError, match="replay|Replay"):
        replay.generate(changed, repair_hint=hint)
    assert provider.calls == 0


def test_invalid_model_output_is_saved_before_downstream_validation(tmp_path):
    from clipflow.application.model_recording import ModelRecording

    recorder = ModelRecording(Provider(["invalid JSON"]), tmp_path / "run")
    with pytest.raises(ValueError):
        Choice.model_validate_json(recorder.generate(request()))
    assert len(list((tmp_path / "run").glob("*.json"))) == 1
    assert ModelRecording(Provider(), tmp_path / "run", replay=True).generate(request()) == "invalid JSON"


def test_parallel_recordings_keep_exact_requests_and_replay_independently(tmp_path):
    from clipflow.application.model_recording import ModelRecording

    barrier = Barrier(4, timeout=3)

    class Parallel:
        name, model = "offline", "parallel"
        supports_concurrent_requests = True

        def generate(self, prepared, repair_hint=None):
            barrier.wait()
            return json.dumps({"scene_id": prepared.storyboard["index"]})

    requests = [replace(request(), storyboard={"index": i}) for i in range(4)]
    recorder = ModelRecording(Parallel(), tmp_path / "parallel")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(recorder.generate, requests))
    assert [json.loads(raw)["scene_id"] for raw in results] == list(range(4))
    records = list((tmp_path / "parallel").glob("*.json"))
    assert len(records) == 4
    assert {json.loads(p.read_text(encoding="utf-8"))["request"]["storyboard"]["index"]
            for p in records} == set(range(4))

    class Forbidden(Parallel):
        def generate(self, *args, **kwargs):
            pytest.fail("Replay must not call the provider")

    replay = ModelRecording(Forbidden(), tmp_path / "parallel", replay=True)
    assert [json.loads(replay.generate(prepared))["scene_id"]
            for prepared in reversed(requests)] == [3, 2, 1, 0]


def test_corrupted_record_is_rejected_without_network(tmp_path):
    from clipflow.application.model_recording import ModelRecording

    ModelRecording(Provider(), tmp_path / "run").generate(request())
    path = next((tmp_path / "run").glob("*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["response"] = "changed response"
    path.write_text(json.dumps(data), encoding="utf-8")
    provider = Provider()
    with pytest.raises(RuntimeError, match="replay|Replay"):
        ModelRecording(provider, tmp_path / "run", replay=True).generate(request())
    assert provider.calls == 0




