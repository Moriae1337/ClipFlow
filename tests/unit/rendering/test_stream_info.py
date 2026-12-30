"""Check display geometry and preview restrictions independently of the installed codecs."""

import pytest

from clipflow.picture.rendering import stream_info


@pytest.mark.parametrize(("rotation", "size", "rotated"), [
    (-90, (576, 768), True),
    (180, (768, 576), True),
    (360, (768, 576), False),
])
def test_display_size_accounts_for_pixel_aspect_before_rotation(rotation, size, rotated):
    stream = dict(width=720, height=576, sample_aspect_ratio="16:15", side_data_list=[{}, {"rotation": rotation}])
    assert stream_info.shown_size(stream) == size
    assert stream_info.has_rotation(stream) is rotated


def test_raw_preview_requires_yuv420p_and_excludes_hdr():
    assert stream_info.is_sdr_yuv420p({"pix_fmt": "yuv420p"})
    assert not stream_info.is_sdr_yuv420p({"pix_fmt": "yuv420p10le"})
    for transfer in ("smpte2084", "arib-std-b67"):
        assert not stream_info.is_sdr_yuv420p(dict(pix_fmt="yuv420p", color_transfer=transfer))
