"""Offline provider contracts for payloads, response extraction and retry boundaries."""

import importlib
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from clipflow.contracts.inference import DirectorRequest, TransientDirectorProviderError
from clipflow.contracts.media import SceneCard
from clipflow.planning.models import MusicPacingPlan


def capture_request(monkeypatch, name, hint):
    """Capture the actual transport boundary without sending a request."""
    module = importlib.import_module("clipflow.planning.adapters." + name)
    provider_class = getattr(
        module, {"openai": "OpenAI", "anthropic": "Anthropic", "gemini": "Gemini"}[name] + "DirectorProvider"
    )
    captured = {}
    monkeypatch.setattr(module, "annotate_trace", lambda **values: captured.update(usage=values))
    response = {"usage": {"input_tokens": 7, "output_tokens": 3}}
    response.update(
        {"output": [{"content": [{"type": "output_text", "text": "chosen"}]}]}
        if name == "openai"
        else {"content": [{"type": "text", "text": "chosen"}]}
    )

    def http(request, timeout):
        captured.update(
            url=request.full_url,
            headers=dict(request.header_items()),
            body=json.loads(request.data),
            timeout=timeout,
        )
        return BytesIO(json.dumps(response).encode())

    if name != "gemini":
        monkeypatch.setattr(module, "urlopen", http)
    else:
        genai = pytest.importorskip("google.genai")

        def generate_content(*, model, contents, config):
            captured.update(
                model=model,
                contents=[
                    part if isinstance(part, str) else part.model_dump(mode="json", exclude_none=True)
                    for part in contents
                ],
                config=dict(
                    system_instruction=config.system_instruction,
                    response_mime_type=config.response_mime_type,
                    response_schema=config.response_schema.model_json_schema(),
                ),
            )
            return SimpleNamespace(
                text="chosen", usage_metadata=SimpleNamespace(prompt_token_count=7, candidates_token_count=3)
            )

        def client(*, api_key, http_options):
            captured.update(
                api_key=api_key,
                timeout=http_options.timeout,
                retry=dict(
                    attempts=http_options.retry_options.attempts,
                    http_status_codes=http_options.retry_options.http_status_codes,
                ),
            )
            return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        monkeypatch.setattr(genai, "Client", client)
    request = DirectorRequest(
        "Keep the exact system prompt.",
        {"brief": "Нанамі", "version": "offline"},
        [SceneCard(9, b"second", "image/png"), SceneCard(2, b"first", "image/jpeg")],
        MusicPacingPlan,
    )
    provider = provider_class(api_key="offline", model="offline-model", timeout_seconds=17)
    captured["result"] = provider.generate(request, repair_hint=hint)
    return captured


@pytest.mark.parametrize("name", ["openai", "anthropic", "gemini"])
@pytest.mark.parametrize("hint", [None, "Repair the invalid plan."])
def test_provider_wire_contract_matches_original(monkeypatch, name, hint):
    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "planning_adapter_contract.json").read_text(encoding="utf-8")
    )
    assert capture_request(monkeypatch, name, hint) == expected[name + ("_repair" if hint else "")]


@pytest.mark.parametrize("name", ["openai", "anthropic"])
@pytest.mark.parametrize("status,attempts", [(400, 1), (429, 2), (503, 2)])
def test_http_error_retry_and_failure_boundaries(monkeypatch, name, status, attempts):
    module = importlib.import_module("clipflow.planning.adapters." + name)
    base = importlib.import_module("clipflow.planning.adapters.base")
    provider_class = getattr(module, ("OpenAI" if name == "openai" else "Anthropic") + "DirectorProvider")
    calls, sleeps = [], []

    def fail(request, timeout):
        calls.append(request)
        raise HTTPError(request.full_url, status, "offline", {}, BytesIO(b"failure"))

    monkeypatch.setattr(module, "urlopen", fail)
    monkeypatch.setattr(base.time, "sleep", sleeps.append)
    provider = provider_class(api_key="offline", attempts=2)
    error_type = RuntimeError if status == 400 else TransientDirectorProviderError
    with pytest.raises(error_type) as failure:
        provider.generate(DirectorRequest("system", {}, [], MusicPacingPlan))
    assert len(calls) == attempts
    assert sleeps == ([1] if attempts == 2 else [])
    if status == 400:
        label = "OpenAI" if name == "openai" else "Anthropic"
        assert str(failure.value) == f"{label} request failed (400): failure"
    else:
        assert failure.value.cause.code == status


def test_schema_converters_have_one_lightweight_owner():
    from clipflow.planning.adapters import schemas

    assert schemas._strict_schema.__module__ == schemas.__name__
    assert schemas._anthropic_schema.__module__ == schemas.__name__


@pytest.mark.parametrize(
    "name,payload,expected",
    [
        ("openai", {"output_text": "direct", "output": []}, "direct"),
        (
            "openai",
            {"output_text": "", "output": [{"content": [{"type": "output_text", "text": "nested"}]}]},
            "nested",
        ),
        ("openai", {"output": [{"content": [{"type": "output_text"}]}]}, ""),
        (
            "anthropic",
            {
                "content": [
                    {"type": "tool_use"},
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"},
                ]
            },
            "first",
        ),
        ("anthropic", {"content": [{"type": "text"}]}, ""),
    ],
)
def test_response_text_preserves_existing_fallbacks(name, payload, expected):
    module = importlib.import_module("clipflow.planning.adapters." + name)
    assert module._response_text(payload) == expected


@pytest.mark.parametrize(
    "name,message",
    [
        ("openai", "OpenAI response did not contain output text."),
        ("anthropic", "Anthropic response did not contain text output."),
    ],
)
def test_response_without_text_retains_failure(name, message):
    module = importlib.import_module("clipflow.planning.adapters." + name)
    with pytest.raises(RuntimeError) as failure:
        module._response_text({})
    assert str(failure.value) == message
