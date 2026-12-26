"""Safety checks for user-initiated Settings actions."""

from types import SimpleNamespace

import pytest

from clipflow.setup import connection


def test_storage_headers_count_shared_paths_once_and_estimate_missing_models(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from clipflow.live.window.panels import storage

    monkeypatch.setattr(storage, "folders", lambda _: dict(cache=tmp_path, library=tmp_path))
    monkeypatch.setattr(storage.projects, "scan", lambda _: [])
    (tmp_path / "clip").write_bytes(b"clip")
    assert storage.summary(tmp_path) == "Storage used  4 B"
    model = dict(group="local", state="ready", id="film", removal=dict(size=3000000))
    assert storage.model_summary([model]) == "3 MB installed  /  3 MB total"
    missing = dict(group="local", state="download", id="slow_motion")
    assert storage.model_summary([model, missing, dict(group="tool")]) == "3 MB installed  /  ~35 MB total"


def test_service_check_never_follows_redirects_or_returns_key(monkeypatch):
    calls = []
    monkeypatch.setenv("PIXABAY_API_KEY", "test-token")
    response = SimpleNamespace(status=302, read=lambda _: b'{"hits":[]}')
    client = SimpleNamespace(request=lambda method, path, headers: calls.append((method, path)),
                             getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(connection, "HTTPSConnection", lambda host, timeout: client)
    result = connection.check("PIXABAY_API_KEY")
    assert len(calls) == 1 and "test-token" in calls[0][1]
    assert "test-token" not in result and "successful" not in result
    response.status = 200
    assert connection.check("PIXABAY_API_KEY") == "Connection successful."


def test_preview_quality_caps_only_the_display_copy(monkeypatch):
    pytest.importorskip("PySide6.QtMultimedia")
    from PySide6.QtGui import QImage
    from PySide6.QtMultimedia import QVideoFrame

    from clipflow.live.window.playback import _picture

    image = QImage(720, 1280, QImage.Format.Format_RGB32)
    image.fill(0)
    frame = QVideoFrame(image)
    monkeypatch.setenv("CLIPFLOW_PREVIEW_QUALITY", "480")
    assert 479 <= _picture(frame, (1920, 1080)).width() <= 480
    monkeypatch.delenv("CLIPFLOW_PREVIEW_QUALITY")
    assert _picture(frame, (1920, 1280)).size() == image.size()
