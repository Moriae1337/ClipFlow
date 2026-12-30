"""Check stream selection, missing tags and compatibility of the existing inventory."""
import json

import pytest

from clipflow.source import inventory


def test_no_video(monkeypatch, tmp_path):
    response = json.dumps({"streams": [{"codec_type": "audio"}]})
    monkeypatch.setattr(inventory, "_probe_json", lambda path, entries: response)
    with pytest.raises(ValueError, match="video stream"):
        inventory.probe_color_metadata(tmp_path / "audio.mp4")
