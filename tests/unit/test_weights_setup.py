import hashlib
import io
import json
from urllib.error import HTTPError, URLError

import pytest

from clipflow.core.files import write_json_atomic
from clipflow.setup import downloads, models, weights


@pytest.fixture(autouse=True)
def own_settings_folder(monkeypatch, tmp_path):
    """Downloads report their progress next to the settings file."""
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))


def _pin(monkeypatch, tmp_path, data: bytes):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path / "sam"))
    entry = weights.FILES["sam"]
    pinned = entry[:3] + ("https://example.invalid/tiny.pt", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(weights.FILES, "sam", pinned)


@pytest.mark.parametrize(("error", "calls", "reason"), [
    (HTTPError("private", 503, "secret", {}, None), 3, "HTTP 503"),
    (HTTPError("private", 403, "secret", {}, None), 1, "HTTP 403"),
    (URLError(TimeoutError()), 3, "timeout"),
    (PermissionError("secret"), 1, "permission denied"),
])
def test_download_failures_show_safe_reason_and_retry_transient_errors(
    monkeypatch, tmp_path, error, calls, reason
):
    _pin(monkeypatch, tmp_path, b"model")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(1)
        raise error

    monkeypatch.setattr(models.exported, "published", lambda: False)
    monkeypatch.setattr(models, "find_spec", lambda name: True)
    monkeypatch.setattr(models.exported, "report", lambda *args: None)
    monkeypatch.setattr(weights, "urlopen", fail)
    monkeypatch.setattr("clipflow.setup.settings.apply", lambda: None)
    monkeypatch.setattr("clipflow.setup.api_keys.apply", lambda: None)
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

    assert weights.prepare_file("sam", fetch=False, opener=opener)["status"] == "missing" and not calls
    assert weights.prepare_file("sam", fetch=True, opener=opener)["status"] == "present"
    assert (tmp_path / "sam/tiny.pt").read_bytes() == data and calls == ["https://example.invalid/tiny.pt"]
    assert weights.prepare_file("sam", fetch=True, opener=opener)["cache_hit"] and len(calls) == 1


def test_a_wrong_or_short_download_leaves_nothing_behind(monkeypatch, tmp_path):
    _pin(monkeypatch, tmp_path, b"expected-bytes")
    for body, error in [(b"tampered-byte!", "checksum_mismatch"), (b"short", "incomplete"),
                        (b"expected-bytes-and-more", "too_large")]:
        result = weights.prepare_file("sam", fetch=True, opener=lambda r, timeout, b=body: io.BytesIO(b))
        assert result == dict(profile="sam", file="tiny.pt", status="error", error=error)
        assert list((tmp_path / "sam").iterdir()) == []


def test_the_demucs_check_wants_the_copy_the_separator_loads(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "model_snapshot", lambda profile, local_only: tmp_path)
    assert models.prepare_model("demucs")["status"] == "missing"
    for name in ("955717e8.safetensors", "htdemucs.yaml"):
        (tmp_path / name).write_bytes(b"model")
    assert models.prepare_model("demucs")["status"] == "present"


@pytest.mark.parametrize("frozen", [False, True])
def test_the_child_process_entry_prints_one_json_report(monkeypatch, capsys, frozen):
    from clipflow import cli

    calls = []
    monkeypatch.setattr(cli.settings, "apply", lambda: calls.append("settings"))
    monkeypatch.setattr(cli.api_keys, "apply", lambda: calls.append("keys"))
    monkeypatch.setattr(models, "model_report", lambda profile, fetch: dict(profile=profile, status="present"))
    result = cli.main(["download-model", "sam"]) if frozen else models.main(["sam"])
    assert result == 0
    assert calls == ["settings", "keys"]
    assert json.loads(capsys.readouterr().out) == dict(profile="sam", status="present")


def test_download_status_counts_bytes_and_marks_quiet_downloads_stopped(monkeypatch, tmp_path):
    data = b"weights" * 1000
    seen = []
    with monkeypatch.context() as patch:
        _pin(patch, tmp_path, data)
        patch.setattr(downloads, "progress", lambda done, total: seen.append((done, total)))
        weights.prepare_file("sam", fetch=True, opener=lambda r, timeout: io.BytesIO(data))
    assert seen[-1] == (len(data), len(data))

    downloads.begin("sam")
    downloads.progress(30, 120)
    downloads.finish(dict(status="error", error="network"))
    assert downloads.read("sam") | dict(updated=0, started=0, pid=0) == dict(
        profile="sam", state="failed", done=30, total=120, reason="network", updated=0, started=0, pid=0)
    write_json_atomic(downloads._file("bandit"), dict(state="running", updated=1.0))
    assert downloads.read_all()["bandit"]["state"] == "stopped"


def test_upscale_profiles_report_and_fetch_pinned_weights(monkeypatch, tmp_path):
    from clipflow.picture.rendering.enhance import enhancement_models

    seen = []
    monkeypatch.setattr(downloads, "progress", lambda done, total: seen.append((done, total)))
    monkeypatch.setenv("CLIPFLOW_ENHANCEMENT_DIR", str(tmp_path))
    # Exercise the pinned PyTorch download even in an ONNX-only build environment.
    monkeypatch.setattr(models, "find_spec", lambda name: object() if name == "torch" else None)
    monkeypatch.setattr(models.exported, "published", lambda: False)
    monkeypatch.setattr(models.exported, "report", lambda profile, workspace: None)
    data = b"anime-weights"
    monkeypatch.setitem(enhancement_models.WEIGHTS, "anime",
                        ("https://example.invalid/anime.pth", len(data), hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(enhancement_models, "urlopen", lambda url, timeout: io.BytesIO(data))
    assert models.prepare_model("upscale_anime")["status"] == "missing"
    assert models.prepare_model("upscale_anime", fetch=True)["status"] == "present"
    assert seen == [(len(data), len(data))]
    assert (tmp_path / "anime.pth").read_bytes() == data
    monkeypatch.setattr(enhancement_models, "urlopen", lambda url, timeout: io.BytesIO(b"tampered-data"))
    (tmp_path / "anime.pth").unlink()
    assert models.prepare_model("upscale_anime", fetch=True)["error"] == "checksum_mismatch"
