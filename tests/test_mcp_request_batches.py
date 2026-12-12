"""Batch MCP handoffs: several pending requests read with inline cards and answered together."""

import json
import threading

import pytest

from clipflow.application.mcp.bridge import ConnectedModel
from clipflow.contracts.inference import ModelRequest
from clipflow.scenes.models import SceneCard, SceneDescriptionBatch

pytest.importorskip("mcp")



def submit_seen(model, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    pending = model.pending(request_id)
    for card in (pending or {}).get("scene_cards", []):
        model.card(request_id, card["scene_id"])
    return model.submit(request_id, response)

class BridgeJobs:
    """The job operations the tools use, backed by one real connected-model bridge."""

    def __init__(self, model):
        self.model = model

    def pending_ids(self, job_id):
        return self.model.pending_ids()

    def request(self, job_id, request_id=None):
        return self.model.pending(request_id)

    def response_cards(self, job_id, request_id):
        return self.model.response_cards(request_id)

    def record_included(self, job_id, included):
        self.model.record_included(included)

    def card(self, job_id, request_id, scene_id):
        return self.model.card(request_id, scene_id)

    def submit(self, job_id, request_id, response):
        self.model.submit(request_id, response)

    def status(self, job_id, wait_seconds=0):
        return {"pending_request_ids": self.model.pending_ids()}


def description_request(tag, count=2):
    cards = [SceneCard(i, f"{tag}-image-{i}".encode(), "image/jpeg") for i in range(count)]
    return ModelRequest(system_prompt="Describe", storyboard={"tag": tag}, scene_cards=cards,
                        response_schema=SceneDescriptionBatch)


def answer(count):
    return json.dumps({"descriptions": [
        dict(scene_id=i, subject="A figure", action="Stands", final_visible_state="Standing",
             action_completion="uncertain", uncertainty="Sampled stills") for i in range(count)
    ]})


def call(server, name, arguments):
    import anyio

    async def run():
        return await server.call_tool(name, arguments)

    return anyio.run(run)


def content_blocks(result):
    blocks = result[0] if isinstance(result, tuple) else result
    return [(block.type, getattr(block, "text", None)) for block in blocks]


def publish(model, requests):
    answers, threads = {}, []
    for tag, request in requests.items():
        thread = threading.Thread(target=lambda t=tag, r=request: answers.__setitem__(t, model.generate(r)))
        thread.start()
        threads.append(thread)
    for _ in range(200):
        if len(model.pending_ids()) == len(requests):
            break
        threading.Event().wait(0.01)
    return answers, threads


def test_pending_requests_arrive_with_labelled_cards_and_are_answered_together():
    from clipflow.interfaces.mcp.tools import create_server

    model = ConnectedModel(max_pending=2, timeout_seconds=10)
    answers, threads = publish(model, {"a": description_request("a"), "b": description_request("b")})
    server = create_server(BridgeJobs(model))

    blocks = content_blocks(call(server, "get_model_requests",
                                 {"job_id": "job", "max_requests": 2, "layout": "cards"}))
    requests = [json.loads(text) for kind, text in blocks if kind == "text" and text.startswith("{")]
    assert [r["storyboard"]["tag"] for r in requests] == ["a", "b"]
    assert [kind for kind, _ in blocks].count("image") == 4
    labels = [text for kind, text in blocks if kind == "text" and text.startswith("request_id=")]
    assert labels == [f"request_id={r['request_id']} scene_id={i}" for r in requests for i in (0, 1)]

    submitted = call(server, "submit_model_responses", {
        "job_id": "job", "responses": {r["request_id"]: answer(2) for r in requests}})
    payload = json.loads(content_blocks(submitted)[0][1])
    assert set(payload["results"].values()) == {"accepted"}
    for thread in threads:
        thread.join(5)
    assert set(answers) == {"a", "b"}


def test_invalid_sibling_stays_pending_while_valid_answer_is_delivered():
    from clipflow.interfaces.mcp.tools import create_server

    model = ConnectedModel(max_pending=2, timeout_seconds=10)
    answers, threads = publish(model, {"a": description_request("a"), "b": description_request("b")})
    server = create_server(BridgeJobs(model))
    first, second = model.pending_ids()
    for request_id in (first, second):  # as get_model_requests would hand them out
        for card in model.pending(request_id)["scene_cards"]:
            model.card(request_id, card["scene_id"])

    submitted = call(server, "submit_model_responses", {
        "job_id": "job", "responses": {first: answer(2), second: '{"descriptions": "wrong"}'}})
    results = json.loads(content_blocks(submitted)[0][1])["results"]
    assert results[first] == "accepted" and results[second].startswith("rejected:")
    assert model.pending_ids() == [second]
    submit_seen(model, second, answer(2))
    for thread in threads:
        thread.join(5)
    assert set(answers) == {"a", "b"}


def test_cards_beyond_the_inline_budget_point_to_get_scene_card(monkeypatch):
    from clipflow.interfaces.mcp import tools

    model = ConnectedModel(max_pending=1, timeout_seconds=10)
    _, threads = publish(model, {"a": description_request("a", count=3)})
    monkeypatch.setattr(tools, "MAX_INLINE_CARD_BYTES", len(b"a-image-0") * 2)
    server = tools.create_server(BridgeJobs(model))

    blocks = content_blocks(call(server, "get_model_requests", {"job_id": "job", "layout": "cards"}))
    assert [kind for kind, _ in blocks].count("image") == 2
    (deferred,) = [json.loads(text) for kind, text in blocks if kind == "text" and '"inline": false' in text]
    assert deferred["scene_id"] == 2 and deferred["fetch_with"] == "get_scene_card"
    request_id = deferred["request_id"]
    with pytest.raises(ValueError, match="1 scene cards you have not viewed"):
        model.submit(request_id, answer(3))
    call(server, "get_scene_card", dict(job_id="job", request_id=request_id, scene_id=2))
    model.submit(request_id, answer(3))
    for thread in threads:
        thread.join(5)


@pytest.mark.parametrize("max_requests", [0, 9])
def test_request_window_is_bounded(max_requests):
    from clipflow.interfaces.mcp.tools import create_server

    server = create_server(BridgeJobs(ConnectedModel()))
    with pytest.raises(Exception, match="max_requests"):
        call(server, "get_model_requests", {"job_id": "job", "max_requests": max_requests})


def test_edit_preparation_describes_fifteen_scenes_per_request():
    from clipflow.application.generate import DESCRIPTION_BATCH_SIZE

    assert DESCRIPTION_BATCH_SIZE == 15


def jpeg_request(tag, heights):
    import cv2
    import numpy as np

    cards = []
    for i, height in enumerate(heights):
        ok, data = cv2.imencode(".jpg", np.full((height, 1152, 3), 40 * (i + 1), np.uint8))
        cards.append(SceneCard(i, data.tobytes(), "image/jpeg"))
    return ModelRequest(system_prompt="Describe", storyboard={"tag": tag}, scene_cards=cards,
                        response_schema=SceneDescriptionBatch)


def test_sheet_layout_sends_one_labelled_image_per_request_and_short_schema():
    import base64

    import cv2
    import numpy as np

    from clipflow.interfaces.mcp.tools import create_server

    model = ConnectedModel(max_pending=2, timeout_seconds=10)
    _, threads = publish(model, {"a": jpeg_request("a", [240, 720, 480]), "b": jpeg_request("b", [240])})
    server = create_server(BridgeJobs(model))

    result = call(server, "get_model_requests", {"job_id": "job", "include_schema": False})
    blocks = result[0] if isinstance(result, tuple) else result
    images = [b for b in blocks if b.type == "image"]
    (request,) = [json.loads(b.text) for b in blocks if b.type == "text" and b.text.startswith("{")]
    assert len(images) == 1 and request["storyboard"]["tag"] == "a"
    assert request["response_schema"] == {"title": "SceneDescriptionBatch"}
    sheet = cv2.imdecode(np.frombuffer(base64.b64decode(images[0].data), np.uint8), cv2.IMREAD_COLOR)
    assert sheet is not None and sheet.shape[1] < 1300
    for request_id in list(model.pending_ids()):
        submit_seen(model, request_id, answer(len(model.pending(request_id)["scene_cards"])))
    for thread in threads:
        thread.join(5)


def test_compose_batch_sheet_orders_scenes_and_rejects_bad_cards():
    import cv2
    import numpy as np

    from clipflow.scenes.adapters.cards import SHEET_HEADER_HEIGHT, compose_batch_sheet

    cards = list(jpeg_request("a", [240, 480, 240]).scene_cards)
    sheet = cv2.imdecode(np.frombuffer(compose_batch_sheet(cards[::-1], columns=1), np.uint8), cv2.IMREAD_COLOR)
    # One column at 576 px: tiles are scene 0, 1, 2 regardless of input order.
    expected = sum(SHEET_HEADER_HEIGHT + h // 2 + 8 for h in (240, 480, 240))
    assert sheet.shape[:2] == (expected, 584)
    first_tile_pixel = sheet[4 + SHEET_HEADER_HEIGHT + 10, 300]
    assert abs(int(first_tile_pixel[0]) - 40) <= 6
    with pytest.raises(ValueError, match="not a decodable image"):
        compose_batch_sheet([SceneCard(0, b"not a jpeg", "image/jpeg")])
    with pytest.raises(ValueError, match="at least one"):
        compose_batch_sheet([])


def test_compose_batch_sheet_goes_wide_only_when_every_card_is_a_strip():
    import cv2
    import numpy as np

    from clipflow.scenes.adapters.cards import compose_batch_sheet

    def width(heights):
        data = compose_batch_sheet(list(jpeg_request("a", heights).scene_cards))
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[1]

    assert width([240, 480]) == 2 * (576 + 8)
    # A leading strip no longer stretches a taller grid card to 576 px.
    assert width([240, 960]) == 4 * (288 + 8)


def test_unknown_layout_is_rejected():
    from clipflow.interfaces.mcp.tools import create_server

    server = create_server(BridgeJobs(ConnectedModel()))
    with pytest.raises(Exception, match="layout"):
        call(server, "get_model_requests", {"job_id": "job", "layout": "mosaic"})



@pytest.mark.parametrize("limit, returned", [(1, 1), (320 * 1024, 3)])
def test_batches_stop_at_the_response_size_limit_and_report_the_rest(monkeypatch, limit, returned):
    from clipflow.interfaces.mcp import tools

    model = ConnectedModel(max_pending=3, timeout_seconds=10)
    answers, threads = publish(model, {t: description_request(t) for t in "abc"})
    monkeypatch.setattr(tools, "MAX_BATCH_RESPONSE_BYTES", limit)
    server = tools.create_server(BridgeJobs(model))

    blocks = content_blocks(call(server, "get_model_requests",
                                 {"job_id": "job", "max_requests": 3, "layout": "cards"}))
    texts = [json.loads(text) for kind, text in blocks if kind == "text" and text.startswith("{")]
    assert [r["storyboard"]["tag"] for r in texts if "storyboard" in r] == list("abc")[:returned]
    assert [kind for kind, _ in blocks].count("image") == 2 * returned
    more = [r for r in texts if "more_pending" in r]
    assert more == ([] if returned == 3 else [{"more_pending": 2, "reason": "response size limit; call again"}])
    for i, request_id in enumerate(model.pending_ids()):
        if i >= returned:
            with pytest.raises(ValueError, match="2 scene cards you have not viewed"):
                model.submit(request_id, answer(2))
            submit_seen(model, request_id, answer(2))
        else:
            model.submit(request_id, answer(2))
    for thread in threads:
        thread.join(5)
    assert set(answers) == set("abc")


@pytest.mark.parametrize("image_limit, returned", [(8 * 1024 * 1024, 3), (600 * 1024, 1)])
def test_batch_text_limit_ignores_images_until_the_image_cap(monkeypatch, image_limit, returned):
    from clipflow.interfaces.mcp import tools

    def heavy(tag):
        # Two ~200 KB cards: ~530 KB of base64 per request, above the 320 KB text limit.
        cards = [SceneCard(i, bytes(200 * 1024), "image/jpeg") for i in range(2)]
        return ModelRequest(system_prompt="Describe", storyboard={"tag": tag}, scene_cards=cards,
                            response_schema=SceneDescriptionBatch)

    model = ConnectedModel(max_pending=3, timeout_seconds=10)
    answers, threads = publish(model, {t: heavy(t) for t in "abc"})
    monkeypatch.setattr(tools, "MAX_BATCH_IMAGE_BYTES", image_limit)
    server = tools.create_server(BridgeJobs(model))

    blocks = content_blocks(call(server, "get_model_requests",
                                 {"job_id": "job", "max_requests": 3, "layout": "cards"}))
    texts = [json.loads(text) for kind, text in blocks if kind == "text" and text.startswith("{")]
    assert [r["storyboard"]["tag"] for r in texts if "storyboard" in r] == list("abc")[:returned]
    more = [r for r in texts if "more_pending" in r]
    assert more == ([] if returned == 3 else [{"more_pending": 2, "reason": "response size limit; call again"}])
    for i, request_id in enumerate(model.pending_ids()):
        if i >= returned:
            with pytest.raises(ValueError, match="2 scene cards you have not viewed"):
                model.submit(request_id, answer(2))
            submit_seen(model, request_id, answer(2))
        else:
            model.submit(request_id, answer(2))
    for thread in threads:
        thread.join(5)
    assert set(answers) == set("abc")


def black_cards_request(tag, count):
    import cv2
    import numpy as np

    image = bytes(cv2.imencode(".jpg", np.zeros((48, 256, 3), np.uint8))[1])
    cards = [SceneCard(i, image, "image/jpeg") for i in range(count)]
    return ModelRequest(system_prompt="Describe", storyboard={"tag": tag}, scene_cards=cards,
                        response_schema=SceneDescriptionBatch)


def test_an_answer_waits_until_its_cards_were_handed_out_and_single_reads_bring_them():
    from clipflow.interfaces.mcp.tools import create_server

    model = ConnectedModel(max_pending=1, timeout_seconds=10)
    answers, threads = publish(model, {"a": black_cards_request("a", 40)})
    server = create_server(BridgeJobs(model))
    (request_id,) = model.pending_ids()
    # Live 583d: outlines were answered by scripts from text alone; never more than a schema check.
    for _ in range(3):
        with pytest.raises(ValueError, match="40 scene cards you have not viewed"):
            model.submit(request_id, answer(40))
    blocks = content_blocks(call(server, "get_model_request", {"job_id": "job"}))
    assert json.loads(blocks[0][1])["request_id"] == request_id
    # 40 cards come as sheets of 16, 16 and 8 instead of one sheet too tall to read.
    assert [kind for kind, _ in blocks[1:]] == ["text", "image"] * 3
    assert "sheet 3:" in blocks[5][1]
    model.submit(request_id, answer(40))
    for thread in threads:
        thread.join(5)
    assert set(answers) == {"a"}


def test_sheet_over_the_default_text_budget_does_not_count_as_delivered():
    from clipflow.interfaces.mcp import tools

    model = ConnectedModel(max_pending=2, timeout_seconds=10)
    requests = {tag: black_cards_request(tag, 2) for tag in "ab"}
    for request in requests.values():
        request.storyboard["extra"] = "x" * (tools.MAX_BATCH_RESPONSE_BYTES // 2)
    answers, threads = publish(model, requests)
    first_id, second_id = model.pending_ids()
    server = tools.create_server(BridgeJobs(model))
    blocks = content_blocks(call(server, "get_model_requests", dict(job_id="job", max_requests=2)))
    assert sum(kind == "image" for kind, _ in blocks) == 1
    model.submit(first_id, answer(2))
    with pytest.raises(ValueError, match="2 scene cards you have not viewed"):
        model.submit(second_id, answer(2))
    call(server, "get_model_request", dict(job_id="job", request_id=second_id))
    model.submit(second_id, answer(2))
    for thread in threads:
        thread.join(5)
    assert set(answers) == {"a", "b"}
