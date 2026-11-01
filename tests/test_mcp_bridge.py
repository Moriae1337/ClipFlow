"""Connected agents answer exact pending requests without inference transports."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import BaseModel

from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import SceneCard


class Answer(BaseModel):
    scene: int


def wait_pending(bridge):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        pending = bridge.pending()
        if pending is not None:
            return pending
        time.sleep(0.005)
    pytest.fail("Model request was never published")


def test_agent_sees_evidence_and_answers_each_request_once():
    from clipflow.application.mcp.bridge import ConnectedModel

    bridge = ConnectedModel(model="test-model", timeout_seconds=3)
    request = ModelRequest("Original prompt", {"beat": 2.5}, [SceneCard(7, b"jpeg", "image/jpeg")], Answer)
    with ThreadPoolExecutor() as worker:
        result = worker.submit(bridge.generate, request)
        pending = wait_pending(bridge)
        assert pending["system_prompt"] == "Original prompt"
        assert pending["storyboard"] == {"beat": 2.5}
        assert pending["response_schema"]["required"] == ["scene"]
        assert bridge.card(pending["request_id"], 7).image_bytes == b"jpeg"
        for invalid in ('{}', '{"scene":NaN}', '{"scene":7,"extra":1e999}', 'not json'):
            with pytest.raises(ValueError):
                bridge.submit(pending["request_id"], invalid)
            assert bridge.pending()["request_id"] == pending["request_id"]
        answer = '{"scene": 7}'
        bridge.submit(pending["request_id"], answer)
        assert result.result(timeout=2) == answer
        with pytest.raises(ValueError):
            bridge.submit(pending["request_id"], answer)
        repaired = worker.submit(bridge.generate, request, "Choose a different scene")
        second = wait_pending(bridge)
        assert second["request_id"] != pending["request_id"]
        assert second["repair_hint"] == "Choose a different scene"
        with pytest.raises(ValueError):
            bridge.submit(pending["request_id"], answer)
        with pytest.raises(ValueError):
            bridge.card(second["request_id"], 999)
        bridge.submit(second["request_id"], json.dumps({"scene": 2}))
        assert json.loads(repaired.result(timeout=2)) == {"scene": 2}


def test_cancel_wakes_waiting_model_and_deadline_is_not_transient():
    from clipflow.application.mcp.bridge import ConnectedModel, EditCancelled
    from clipflow.contracts.inference import TransientDirectorProviderError

    request = ModelRequest("prompt", {}, [], Answer)
    bridge = ConnectedModel(timeout_seconds=3)
    assert bridge.description_cache_enabled is False
    with ThreadPoolExecutor() as worker:
        result = worker.submit(bridge.generate, request)
        wait_pending(bridge)
        bridge.cancel()
        with pytest.raises(EditCancelled):
            result.result(timeout=2)
    assert bridge.pending() is None
    with pytest.raises(TimeoutError) as caught:
        ConnectedModel(timeout_seconds=0.01).generate(request)
    assert not isinstance(caught.value, TransientDirectorProviderError)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_deadline_must_be_finite_and_positive(timeout):
    from clipflow.application.mcp.bridge import ConnectedModel

    with pytest.raises(ValueError):
        ConnectedModel(timeout_seconds=timeout)
