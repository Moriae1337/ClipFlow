"""Local OpenAI-compatible servers answer like an API; the job chooses images only or every request."""

import json
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import pytest

from clipflow.contracts.inference import DirectorRequest
from clipflow.contracts.media import SceneCard
from clipflow.planning.adapters import local
from clipflow.scenes.models import SearchVerification


class Reply(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def serve(monkeypatch, servers, answers=None):
    """Fake ``urlopen``: ``servers`` maps base URL to model ids; chat posts pop ``answers``."""
    posts = []

    def urlopen(target, timeout=None):
        if isinstance(target, str):
            base = target.rsplit("/models", 1)[0]
            if base not in servers:
                raise URLError("refused")
            return Reply(json.dumps({"data": [{"id": m} for m in servers[base]]}).encode())
        posts.append(json.loads(target.data))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Reply(json.dumps(answer).encode())

    monkeypatch.setattr(local, "urlopen", urlopen)
    return posts


def ok(text):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}


def test_the_only_loaded_model_of_the_first_answering_server_is_chosen(monkeypatch):
    serve(monkeypatch, {"http://localhost:11434/v1": ["gemma"]})
    assert local.find_local_server() == ("http://localhost:11434/v1", "gemma")
    serve(monkeypatch, {"http://box:9000/v1": ["a", "b"]})
    assert local.find_local_server("http://box:9000/v1/", "b") == ("http://box:9000/v1", "b")
    with pytest.raises(ValueError, match="pass local_model, one of: a, b"):
        local.find_local_server("http://box:9000/v1")
    serve(monkeypatch, {})
    with pytest.raises(ValueError, match="No local model server"):
        local.find_local_server()


def test_cards_go_as_labelled_images_with_the_schema(monkeypatch):
    posts = serve(monkeypatch, {"http://localhost:1234/v1": ["gemma"]}, [ok('{"x": 1}')])
    provider = local.LocalDirectorProvider()
    request = DirectorRequest("system", {"k": 1}, [SceneCard(9, b"b", "image/png"), SceneCard(2, b"a", "image/jpeg")],
                              SearchVerification)
    assert provider.generate(request) == '{"x": 1}'
    body = posts[0]
    assert body["model"] == "gemma" and body["messages"][0] == {"role": "system", "content": "system"}
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "text", "image_url", "text", "image_url"]
    assert parts[1]["text"] == "SCENE_CARD scene_id=2"
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert body["response_format"]["type"] == "json_schema"


def test_a_server_that_rejects_the_schema_is_asked_for_plain_json(monkeypatch):
    rejected = HTTPError("u", 400, "bad", {}, BytesIO(b"schema"))
    posts = serve(monkeypatch, {"http://localhost:1234/v1": ["gemma"]}, [rejected, ok("{}")])
    request = DirectorRequest("system", {}, [], SearchVerification)
    assert local.LocalDirectorProvider().generate(request) == "{}"
    assert [p["response_format"]["type"] for p in posts] == ["json_schema", "json_object"]


def test_scope_all_gives_every_request_to_the_local_model(monkeypatch, tmp_path):
    from clipflow import bootstrap
    from clipflow.application.mcp.operations import EditOperations
    from clipflow.application.mcp.routing import RoutedModel

    made = []
    monkeypatch.setattr(bootstrap, "create_vision_provider",
                        lambda name, root, url=None, model=None: made.append((name, url, model)) or "local-model")
    job = SimpleNamespace(model=SimpleNamespace(name="agent", model="m"), vision_provider="local", workspace=SimpleNamespace(root=tmp_path),
                          local_url="http://box/v1", local_model="gemma", model_scope="all")
    assert EditOperations._song_model(None, job) == "local-model"
    assert made == [("local", "http://box/v1", "gemma")]
    job.model_scope = "images"
    assert isinstance(EditOperations._song_model(None, job), RoutedModel)


@pytest.mark.parametrize("kwargs, message", [
    (dict(model_scope="all"), "model_scope"),
    (dict(vision_provider="local", model_scope="some"), "model_scope"),
    (dict(local_model="gemma"), "local_url and local_model"),
])
def test_wrong_model_settings_are_rejected(tmp_path, kwargs, message):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    (tmp_path / "a.mp3").write_bytes(b"a")
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError, match=message):
            jobs.start_song_edit("v.mp4", "a.mp3", "Brief", **kwargs)
    finally:
        jobs.close()


def test_embedding_models_are_not_chosen_to_answer(monkeypatch):
    serve(monkeypatch, {"http://localhost:1234/v1": ["gemma", "text-embedding-nomic-embed-text-v1.5"]})
    assert local.find_local_server() == ("http://localhost:1234/v1", "gemma")


def test_an_answer_lost_to_a_short_context_says_so(monkeypatch):
    empty = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
             "usage": {"prompt_tokens": 7019, "completion_tokens": 1173}}
    serve(monkeypatch, {"http://localhost:1234/v1": ["gemma"]}, [empty])
    with pytest.raises(RuntimeError, match=r"no answer \(length, 7019 prompt \+ 1173 answer tokens\).*longer context"):
        local.LocalDirectorProvider().generate(DirectorRequest("system", {}, [], SearchVerification))


def test_repair_preserves_unicode_and_strict_nested_objects():
    request = DirectorRequest("system", {"k": "кадр"}, [], SearchVerification)
    body = local._chat_body(request, "model", "retry", strict=True)
    assert body["messages"][1]["content"] == [{
        "type": "text",
        "text": 'retry\nStoryboard metadata:\n{"k": "кадр"}\nThe following labelled images are scene cards.',
    }]
    nested = {"type": "object", "properties": {"x": {"type": "integer", "default": 1}}}
    assert local._strict_schema({"anyOf": [nested]}) == {"anyOf": [{
        "type": "object", "properties": {"x": {"type": "integer"}},
        "required": ["x"], "additionalProperties": False,
    }]}


@pytest.mark.parametrize("status", [403, 429, 503])
def test_local_retries_only_transient_http_errors(monkeypatch, status):
    from clipflow.contracts.inference import TransientDirectorProviderError
    from clipflow.planning.adapters import base

    errors = [HTTPError("u", status, "offline", {}, BytesIO(b"failure")) for _ in range(2)]
    posts = serve(monkeypatch, {"http://localhost:1234/v1": ["model"]}, errors)
    sleeps = []
    monkeypatch.setattr(base.time, "sleep", sleeps.append)
    expected = RuntimeError if status == 403 else TransientDirectorProviderError
    with pytest.raises(expected) as failure:
        local.LocalDirectorProvider().generate(DirectorRequest("system", {}, [], SearchVerification))
    assert len(posts) == (1 if status == 403 else 2)
    assert sleeps == ([] if status == 403 else [1])
    if status != 403:
        assert failure.value.cause.code == status
