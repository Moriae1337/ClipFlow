import hashlib
import io
import json
import sys

from clipflow.application import weights_setup


def _pin(monkeypatch, tmp_path, data: bytes):
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(tmp_path / "sam"))
    entry = weights_setup.FILES["sam"]
    pinned = entry[:3] + ("https://example.invalid/tiny.pt", len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(weights_setup.FILES, "sam", pinned)


def test_a_pinned_model_downloads_once_and_is_verified(monkeypatch, tmp_path):
    data = b"weights" * 1000
    _pin(monkeypatch, tmp_path, data)
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(data)

    assert weights_setup.prepare_file("sam", fetch=False, opener=opener)["status"] == "missing" and not calls
    assert weights_setup.prepare_file("sam", fetch=True, opener=opener)["status"] == "present"
    assert (tmp_path / "sam/tiny.pt").read_bytes() == data and calls == ["https://example.invalid/tiny.pt"]
    assert weights_setup.prepare_file("sam", fetch=True, opener=opener)["cache_hit"] and len(calls) == 1


def test_a_wrong_or_short_download_leaves_nothing_behind(monkeypatch, tmp_path):
    _pin(monkeypatch, tmp_path, b"expected-bytes")
    for body, error in [(b"tampered-byte!", "checksum_mismatch"), (b"short", "incomplete"),
                        (b"expected-bytes-and-more", "too_large")]:
        result = weights_setup.prepare_file("sam", fetch=True, opener=lambda r, timeout, b=body: io.BytesIO(b))
        assert result == dict(profile="sam", file="tiny.pt", status="error", error=error)
        assert list((tmp_path / "sam").iterdir()) == []


def test_the_demucs_check_reads_the_torch_cache_without_importing_torch(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", None)  # Any torch import now fails.
    assert weights_setup.prepare_demucs(fetch=False)["status"] == "missing"
    cached = tmp_path / "hub/checkpoints" / weights_setup.DEMUCS_FILE
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"w" * weights_setup.FILES["demucs"][4])
    assert weights_setup.prepare_demucs(fetch=False)["status"] == "present"


def test_the_child_process_entry_prints_one_json_report(monkeypatch, capsys):
    from clipflow.application import model_setup

    monkeypatch.setattr(model_setup, "model_report", lambda profile, fetch: dict(profile=profile, status="present"))
    assert model_setup.main(["sam"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(profile="sam", status="present")


def test_download_status_counts_bytes_and_marks_quiet_downloads_stopped(monkeypatch, tmp_path):
    from clipflow.application import download_status

    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    _pin(monkeypatch, tmp_path, b"weights" * 1000)
    seen = []
    monkeypatch.setattr(download_status, "progress", lambda done, total: seen.append((done, total)))
    weights_setup.prepare_file("sam", fetch=True, opener=lambda r, timeout: io.BytesIO(b"weights" * 1000))
    assert seen[-1] == (7000, 7000)
    monkeypatch.undo()
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))

    download_status.begin("sam")
    download_status.progress(30, 120)
    download_status.finish(dict(status="error", error="network"))
    assert download_status.read("sam") | dict(updated=0, started=0, pid=0) == dict(
        profile="sam", state="failed", done=30, total=120, reason="network", updated=0, started=0, pid=0)
    download_status._write(download_status._file("bandit"), dict(state="running", updated=1.0))
    assert download_status.read_all()["bandit"]["state"] == "stopped"
