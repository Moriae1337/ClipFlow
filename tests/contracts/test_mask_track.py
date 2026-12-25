"""Check mask timing and serialization without loading a media file."""


import pytest

from clipflow.core.contracts.mask import MaskReference, MaskTrack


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


def test_shared_mask_reference(dancer):
    tracks = {dancer.id: dancer}
    subject = MaskReference(track_id=dancer.id)
    background = MaskReference(track_id=dancer.id, invert=True)

    assert subject.resolve(tracks) is dancer
    assert background.resolve(tracks) is dancer
    assert subject.invert is False
    assert background.invert is True
