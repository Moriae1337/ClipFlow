"""Check stream selection, missing tags and compatibility of the existing inventory."""
import json

import pytest

from clipflow.source import inventory


def stub_streams(monkeypatch, *streams):
    monkeypatch.setattr(inventory, "_probe_json", lambda path, entries: json.dumps({"streams": streams}))


def test_no_video(monkeypatch, tmp_path):
    stub_streams(monkeypatch, {"codec_type": "audio"})
    with pytest.raises(ValueError, match="video stream"):
        inventory.probe_color_metadata(tmp_path / "audio.mp4")
