"""Check mask timing and serialization without loading a media file."""

from fractions import Fraction

import pytest
from pydantic import ValidationError

from clipflow.contracts.mask_track import MaskReference, MaskTrack


@pytest.fixture
def dancer():
    return MaskTrack(
        id="lead_dancer",
        asset_path="masks/dancer.mov",
        source_id="rockstar_preview_v1",
        width=1280,
        height=720,
        start_frame=514,
        frame_count=64,
        fps_num=30,
    )


def test_mask_frame_mapping(dancer):
    assert dancer.frame_at(514) == 0
    assert dancer.frame_at(556) == 42
    assert dancer.frame_at(577) == 63
    for frame in (-1, 513, 578):
        with pytest.raises(ValueError, match="outside mask interval"):
            dancer.frame_at(frame)


@pytest.fixture
def preview():
    return dict(
        source_id="rockstar_preview_v1",
        width=1280,
        height=720,
        fps=Fraction(30, 1),
        total_frames=900,
    )


@pytest.mark.parametrize("total_frames", [900, 578])
def test_compatible_mask(dancer, preview, total_frames):
    preview["total_frames"] = total_frames
    dancer.validate_compatibility(**preview)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"source_id": "rockstar_preview_v2"}, "Mask source mismatch"),
        ({"width": 1920}, "Mask resolution mismatch"),
        ({"height": 1080}, "Mask resolution mismatch"),
        ({"fps": Fraction(60, 1)}, "Mask frame rate mismatch"),
        ({"fps": Fraction(30000, 1001)}, "Mask frame rate mismatch"),
        ({"total_frames": 577}, "Mask exceeds video duration"),
    ],
)
def test_incompatible_mask(dancer, preview, change, message):
    preview.update(change)
    with pytest.raises(ValueError, match=message):
        dancer.validate_compatibility(**preview)


def test_fractional_rate_compatibility(dancer, preview):
    track = dancer.model_copy(update={"fps_num": 60000, "fps_den": 2002})
    preview["fps"] = Fraction(30000, 1001)
    track.validate_compatibility(**preview)

    preview["fps"] = Fraction(2997, 100)
    with pytest.raises(ValueError, match="Mask frame rate mismatch"):
        track.validate_compatibility(**preview)


def test_mask_json_round_trip(dancer):
    assert dancer.fps_den == 1
    assert dancer.channel == "alpha"
    data = dancer.model_dump()
    data.update(channel="luma", fps_num=30000, fps_den=1001, start_frame=0, frame_count=1)
    mask = MaskTrack.model_validate(data)
    assert MaskTrack.model_validate_json(mask.model_dump_json()).model_dump() == data
    assert mask.frame_at(0) == 0
    with pytest.raises(ValueError):
        mask.frame_at(1)


@pytest.mark.parametrize("field", ["width", "height", "fps_num", "fps_den", "frame_count"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
def test_positive_integer_fields(dancer, field, value):
    with pytest.raises(ValidationError):
        MaskTrack.model_validate({**dancer.model_dump(), field: value})


@pytest.mark.parametrize(
    "change",
    [
        {"id": ""},
        {"source_id": ""},
        {"asset_path": ""},
        {"channel": "rgb"},
        {"start_frame": -1},
        {"start_frame": False},
        {"start_frame": 0.5},
        {"unknown": "value"},
    ],
)
def test_invalid_track(dancer, change):
    with pytest.raises(ValidationError):
        MaskTrack.model_validate({**dancer.model_dump(), **change})


def test_track_is_frozen(dancer):
    with pytest.raises(ValidationError, match="frozen"):
        dancer.frame_count = 1


def test_shared_mask_reference(dancer):
    tracks = {dancer.id: dancer}
    subject = MaskReference(track_id=dancer.id)
    background = MaskReference(track_id=dancer.id, invert=True)

    assert subject.resolve(tracks) is dancer
    assert background.resolve(tracks) is dancer
    assert subject.invert is False
    assert background.invert is True


def test_reference_rejects_missing_or_mismatched_track(dancer):
    reference = MaskReference(track_id="other")
    for tracks in ({dancer.id: dancer}, {"other": dancer}):
        with pytest.raises(ValueError, match="Unknown mask track: other"):
            reference.resolve(tracks)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"track_id": ""},
        {"track_id": "subject", "invert": 1},
        {"track_id": "subject", "invert": "false"},
        {"track_id": "subject", "unknown": True},
    ],
)
def test_invalid_reference(fields):
    with pytest.raises(ValidationError):
        MaskReference.model_validate(fields)


def test_reference_json_round_trip(dancer):
    reference = MaskReference(track_id=dancer.id, invert=True)
    restored = MaskReference.model_validate_json(reference.model_dump_json())
    assert restored == reference
    assert restored.resolve({dancer.id: dancer}) is dancer
    with pytest.raises(ValidationError, match="frozen"):
        restored.invert = False
