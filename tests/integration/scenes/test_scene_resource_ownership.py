"""Decoder cleanup with local fakes."""


import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source.scenes import span_decoder as inspector


class Capture:
    def __init__(self, error=None, opened=True):
        self.error = error
        self.opened = opened
        self.releases = 0

    def isOpened(self):
        return self.opened

    def get(self, key):
        if self.error:
            raise self.error
        return 30

    def release(self):
        self.releases += 1


def candidate(start=0, end=3):
    return CandidateSegment(asset_id="v", file_path="fake", source_start=start, source_end=end)


def test_failed_inspector_open_preserves_value_error_when_release_fails(monkeypatch):
    capture = Capture(opened=False)

    def fail_release():
        capture.releases += 1
        raise RuntimeError("cleanup failed")

    capture.release = fail_release
    monkeypatch.setattr(inspector.cv2, "VideoCapture", lambda path: capture)
    with pytest.raises(ValueError, match="Cannot inspect"):
        inspector.SelectedSceneInspector([candidate()]).capture("fake")
    assert capture.releases == 1
