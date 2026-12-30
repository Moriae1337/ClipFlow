"""Check that color inspection requires a video stream."""

from types import SimpleNamespace

import pytest

from clipflow.core import processes
from clipflow.picture.rendering import color


def test_no_video(monkeypatch, tmp_path):
    video = tmp_path / "audio.mp4"
    video.touch()
    monkeypatch.setattr(processes, "run", lambda *args, **kwargs: SimpleNamespace(stdout=b'{"streams": []}'))
    with pytest.raises(ValueError, match="video stream"):
        color.analyze_color(video, [0])
