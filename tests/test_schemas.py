import pytest
from pydantic import ValidationError
from clipflow.contracts.media import MediaAsset, CandidateSegment
from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.contracts.plan import TimelineClip, EditConstraints, EditPlan


def test_media_asset_creation():
    asset = MediaAsset(
        id="clip_01",
        file_path="/videos/raw_01.mp4",
        duration=10.5,
        fps=29.97,
        width=1920,
        height=1080,
        has_audio=True,
    )
    assert asset.id == "clip_01"
    assert asset.fps == 29.97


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


@pytest.mark.parametrize(
    ("speed", "duration"),
    [
        (0.25, 8.0),
        (0.5, 4.0),
        (1.0, 2.0),
        (2.0, 1.0),
    ],
)
def test_timeline_clip_playback_speed(speed, duration):
    clip = TimelineClip(
        asset_path="movie.mp4",
        source_start=100.0,
        source_end=102.0,
        timeline_start=5.0,
        timeline_end=5.0 + duration,
        speed=speed,
    )

    assert clip.clip_duration == pytest.approx(duration)
    assert clip.speed == speed
    assert TimelineClip.model_validate_json(
        clip.model_dump_json()
    ) == clip


def test_timeline_clip_default_speed():
    clip = TimelineClip(
        asset_path="movie.mp4",
        source_start=100.0,
        source_end=102.0,
        timeline_start=5.0,
        timeline_end=7.0,
    )

    assert clip.speed == 1.0


def test_timeline_clip_speed_duration_mismatch():
    with pytest.raises(ValidationError, match="Playback duration"):
        TimelineClip(
            asset_path="movie.mp4",
            source_start=100.0,
            source_end=102.0,
            timeline_start=5.0,
            timeline_end=8.0,
            speed=0.5,
        )


@pytest.mark.parametrize(
    "speed",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_timeline_clip_invalid_speed(speed):
    with pytest.raises(ValidationError):
        TimelineClip(
            asset_path="movie.mp4",
            source_start=100.0,
            source_end=102.0,
            timeline_start=5.0,
            timeline_end=7.0,
            speed=speed,
        )


def test_edit_plan_json_serialization():
    clip1 = TimelineClip(
        asset_path="/videos/raw_01.mp4",
        source_start=0.0,
        source_end=2.0,
        timeline_start=0.0,
        timeline_end=2.0,
    )
    clip2 = TimelineClip(
        asset_path="/videos/raw_02.mp4",
        source_start=1.5,
        source_end=4.0,
        timeline_start=2.0,
        timeline_end=4.5,
    )

    plan = EditPlan(
        music_path="/audio/song.mp3",
        music_start=10.0,
        music_end=14.5,
        clips=[clip1, clip2],
    )

    assert plan.total_visual_duration == 4.5

    # JSON export test
    json_data = plan.model_dump_json()
    assert "/audio/song.mp3" in json_data
    assert "timeline_end" in json_data

    # Deserialization test
    reconstructed = EditPlan.model_validate_json(json_data)
    assert reconstructed.music_end == 14.5
    assert len(reconstructed.clips) == 2
    assert reconstructed.clips[1].asset_path == "/videos/raw_02.mp4"
