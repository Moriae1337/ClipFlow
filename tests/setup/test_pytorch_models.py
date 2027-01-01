import hashlib
import io
from urllib.error import HTTPError, URLError

import pytest

from clipflow.setup import downloads, models, pytorch_models


@pytest.fixture(autouse=True)
def own_settings_folder(monkeypatch, tmp_path):
    """Downloads report their progress next to the settings file."""
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))


def _pin(monkeypatch, tmp_path, data: bytes):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path / "sam"))
    entry = pytorch_models.FILES["sam"]
    pinned = entry[:2] + ("https://example.invalid/tiny.pt", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(pytorch_models.FILES, "sam", pinned)


@pytest.mark.parametrize("published", (True, False))
@pytest.mark.parametrize(("error", "calls", "reason"), [
    (HTTPError("private", 503, "secret", {}, None), 3, "HTTP 503"),
    (HTTPError("private", 403, "secret", {}, None), 1, "HTTP 403"),
    (URLError(TimeoutError()), 3, "timeout"),
    (PermissionError("secret"), 1, "permission denied"),
])
def test_a_failed_download_says_why_and_retries_passing_errors(monkeypatch, tmp_path, published, error, calls, reason):
    _pin(monkeypatch, tmp_path, b"model")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise error

    monkeypatch.setattr(models.onnx_models, "published", lambda: published)
    monkeypatch.setattr(models, "find_spec", lambda name: True)
    monkeypatch.setattr(models.onnx_models, "report", lambda *args: None)
    monkeypatch.setattr(downloads, "urlopen", fail)
    monkeypatch.setattr(models.settings, "apply", lambda: None)
    monkeypatch.setattr("clipflow.setup.api_keys.refresh", lambda: None)
    monkeypatch.setattr("time.sleep", lambda _: None)
    assert models.main(["sam"]) == 1
    assert downloads.read("sam")["reason"] == reason
    assert len(attempts) == calls


def test_a_pinned_model_downloads_once_and_is_verified(monkeypatch, tmp_path):
    data = b"weights" * 1000
    _pin(monkeypatch, tmp_path, data)
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(data)

    assert pytorch_models.prepare_file("sam", fetch=False, opener=opener)["status"] == "missing" and not calls
    assert pytorch_models.prepare_file("sam", fetch=True, opener=opener)["status"] == "present"
    assert (tmp_path / "sam/tiny.pt").read_bytes() == data and calls == ["https://example.invalid/tiny.pt"]
    assert pytorch_models.prepare_file("sam", fetch=True, opener=opener)["cache_hit"] and len(calls) == 1
