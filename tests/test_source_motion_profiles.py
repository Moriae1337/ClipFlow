"""Window shot detection retains measured motion and refuses incomplete or ambiguous sources."""

from dataclasses import asdict

import cv2
import numpy as np
import pytest

from clipflow.scenes.adapters import windows
from clipflow.scenes.adapters.windows import analyze_source_windows


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "motion.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (128, 96))
    assert writer.isOpened()
    for frame_number in range(36):
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        left = frame_number % 80
        cv2.rectangle(frame, (left, 24), (left + 24, 64), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_candidate_summary_matches_its_motion_profile(video):
    measured = analyze_source_windows(video, "source")
    assert measured.complete is True
    assert len(measured.candidates) == len(measured.motion_profiles) == 1
    (candidate,), (profile,) = measured.candidates, measured.motion_profiles
    assert profile.complete is True and profile.fps == 12
    assert candidate.motion_score == pytest.approx(np.mean([s.score for s in profile.samples]))
    assert candidate.peak_motion_time == max(profile.samples, key=lambda s: s.score).time


def test_measured_profile_survives_catalog_and_summary_reimport(video, tmp_path):
    from clipflow.catalog import SourceCatalog

    measured = analyze_source_windows(video, "source")
    profiles = [asdict(profile) for profile in measured.motion_profiles]
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        first = catalog.import_source(video, measured.candidates, analysis_version="v1", motion_profiles=profiles)
        repeated = catalog.import_source(video, measured.candidates, analysis_version="v1")
    assert repeated == first
    assert first["shots"][0]["motion_profile"]["samples"]


def test_partial_decode_cannot_produce_an_analysis(video, monkeypatch):
    native = windows.cv2.VideoCapture

    class ShortCapture:
        def __init__(self, *args):
            self.capture = native(*args)
            self.count = 0

        def read(self):
            self.count += 1
            return self.capture.read() if self.count <= 4 else (False, None)

        def __getattr__(self, name):
            return getattr(self.capture, name)

    monkeypatch.setattr(windows.cv2, "VideoCapture", ShortCapture)
    with pytest.raises(ValueError, match="Incomplete window decode"):
        analyze_source_windows(video, "source")


@pytest.mark.parametrize("probed_duration,ok", [(3.0, True), (4.0, False)])
def test_probed_duration_must_match_the_frame_clock(video, probed_duration, ok):
    if ok:
        assert analyze_source_windows(video, "source", {"duration_seconds": probed_duration}).complete
    else:
        with pytest.raises(ValueError, match="Ambiguous frame clock"):
            analyze_source_windows(video, "source", {"duration_seconds": probed_duration})


@pytest.mark.parametrize("options", [dict(workers=0), dict(workers=17), dict(window_seconds=0)])
def test_invalid_limits_fail_before_decoding(video, options, monkeypatch):
    monkeypatch.setattr(windows, "analyze_window", lambda job: pytest.fail("Decoded with invalid limits"))
    with pytest.raises(ValueError):
        analyze_source_windows(video, "source", **options)
