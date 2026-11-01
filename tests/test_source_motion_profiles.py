"""Retain actual flow samples without changing legacy candidate output."""

from dataclasses import asdict

import cv2
import numpy as np
import pytest

from clipflow.scenes.adapters import analysis


@pytest.fixture
def video(tmp_path, monkeypatch):
    path = tmp_path / "motion.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (128, 96))
    assert writer.isOpened()
    for frame_number in range(36):
        frame = np.zeros((96, 128, 3), dtype=np.uint8)
        left = frame_number % 80
        cv2.rectangle(frame, (left, 24), (left + 24, 64), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    monkeypatch.setattr(analysis, "detect_scene_changes", lambda *args, **kwargs: [(1.0, 2.0)])
    return path


def test_new_operation_retains_samples_and_legacy_schema(video):
    from clipflow.scenes import extract_source_analysis

    legacy = analysis.extract_candidate_segments(str(video))
    measured = extract_source_analysis(str(video))
    assert [c.model_dump() for c in legacy] == [c.model_dump() for c in measured.candidates]
    profile = measured.motion_profiles[0]
    assert profile.complete is True
    assert profile.fps == 12
    assert [s.time for s in profile.samples] == pytest.approx([16 / 12, 20 / 12])
    assert measured.candidates[0].motion_score == pytest.approx(np.mean([s.score for s in profile.samples]))
    peak = max(profile.samples, key=lambda s: s.score)
    assert measured.candidates[0].peak_motion_time == peak.time
    assert "motion_profiles" not in legacy[0].model_dump()


def test_measured_profile_survives_catalog_and_summary_reimport(video, tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.scenes import extract_source_analysis

    measured = extract_source_analysis(str(video))
    profiles = [asdict(profile) for profile in measured.motion_profiles]
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        first = catalog.import_source(video, measured.candidates, analysis_version="v1", motion_profiles=profiles)
        repeated = catalog.import_source(video, measured.candidates, analysis_version="v1")
    assert repeated == first
    assert first["shots"][0]["motion_profile"]["samples"]


def test_partial_decode_is_marked_and_cannot_publish(video, tmp_path, monkeypatch):
    from clipflow.catalog import SourceCatalog
    from clipflow.scenes import extract_source_analysis

    native = analysis.cv2.VideoCapture

    class ShortCapture:
        def __init__(self, *args):
            self.capture = native(*args)
            self.count = 0

        def read(self):
            self.count += 1
            return self.capture.read() if self.count <= 4 else (False, None)

        def __getattr__(self, name):
            return getattr(self.capture, name)

    monkeypatch.setattr(analysis.cv2, "VideoCapture", ShortCapture)
    measured = extract_source_analysis(str(video))
    assert measured.motion_profiles[0].complete is False
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        with pytest.raises(ValueError, match="Incomplete"):
            catalog.import_source(video, measured.candidates, analysis_version="v1",
                                  motion_profiles=[asdict(p) for p in measured.motion_profiles])


def test_truncated_detector_is_not_a_complete_source_analysis(video):
    from clipflow.scenes import extract_source_analysis

    # This fixture deliberately returns only 1--2 s from a 3 s source.
    measured = extract_source_analysis(str(video))
    assert not getattr(measured, "complete", True)


def test_full_detector_and_decode_coverage_is_complete(video, monkeypatch):
    from clipflow.scenes import extract_source_analysis

    monkeypatch.setattr(analysis, "detect_scene_changes", lambda *args, **kwargs: [(0.0, 1.0), (1.0, 3.0)])
    measured = extract_source_analysis(str(video))
    assert measured.complete is True
    assert len(measured.candidates) == len(measured.motion_profiles) == 2


@pytest.mark.parametrize("probed_duration,expected", [(3.0, True), (None, False), (4.0, False)])
def test_duration_metadata_disagreement_uses_independent_video_duration(video, monkeypatch, probed_duration, expected):
    from clipflow.scenes import extract_source_analysis

    native_metadata = analysis.extract_video_metadata

    def rounded_metadata(*args, **kwargs):
        metadata = native_metadata(*args, **kwargs)
        return metadata.model_copy(update={"duration": 3.1})

    monkeypatch.setattr(analysis, "extract_video_metadata", rounded_metadata)
    monkeypatch.setattr(analysis, "detect_scene_changes", lambda *args, **kwargs: [(0.0, 3.0)])
    monkeypatch.setattr(analysis, "_probe_video_duration", lambda path: probed_duration, raising=False)
    assert extract_source_analysis(str(video)).complete is expected
