import pytest
from pydantic import ValidationError

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.plan import TimelineClip


def test_candidate_segment_validation():
    # Valid segment
    seg = CandidateSegment(
        asset_id="clip_01",
        file_path="/videos/raw_01.mp4",
        source_start=1.0,
        source_end=3.5,
        motion_score=0.8,
    )
    assert seg.duration == 2.5

    # Invalid timestamps (end <= start)
    with pytest.raises(ValidationError):
        CandidateSegment(
            asset_id="clip_01",
            file_path="/videos/raw_01.mp4",
            source_start=5.0,
            source_end=2.0,
        )


def test_timeline_clip_matching_duration():
    # Valid clip where source duration == timeline duration
    clip = TimelineClip(
        asset_path="/videos/raw_01.mp4",
        source_start=2.0,
        source_end=4.0,
        timeline_start=0.0,
        timeline_end=2.0,
    )
    assert clip.clip_duration == 2.0

    # Mismatched duration should fail validation
    with pytest.raises(ValidationError):
        TimelineClip(
            asset_path="/videos/raw_01.mp4",
            source_start=2.0,
            source_end=5.0,  # 3.0s duration
            timeline_start=0.0,
            timeline_end=2.0,  # 2.0s duration
        )
