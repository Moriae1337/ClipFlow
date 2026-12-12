"""Check mask timing and serialization without loading a media file."""

import pytest
from pydantic import ValidationError

from clipflow.contracts.mask_track import MaskTrack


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
