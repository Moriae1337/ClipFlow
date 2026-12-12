"""Check stream selection, missing tags and compatibility of the existing inventory."""
import json

import pytest

from clipflow.application.sources import inventory


def stub_streams(monkeypatch, *streams):
    monkeypatch.setattr(inventory, "_probe_json", lambda path, entries: json.dumps({"streams": streams}))


@pytest.mark.parametrize("depth,fmt", [(8, "yuv420p"), (10, "yuv420p10le")])
def test_color_tags_skip_cover(monkeypatch, tmp_path, depth, fmt):
    stub_streams(
        monkeypatch,
        {"codec_type": "video", "index": 0, "disposition": {"attached_pic": 1}},
        {"codec_type": "audio", "index": 1},
        {"codec_type": "video", "index": 2, "pix_fmt": fmt, "bits_per_raw_sample": str(depth),
         "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"},
    )
    assert inventory.probe_color_metadata(tmp_path / "video.mp4") == {
        "stream_index": 2, "pixel_format": fmt, "bit_depth": depth, "color_space": "bt709",
        "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv",
    }


@pytest.mark.parametrize("depth", [None, "N/A", "0", "bad"])
def test_missing_tags_are_not_inferred(monkeypatch, tmp_path, depth):
    stub_streams(monkeypatch, {"codec_type": "video", "index": 0, "color_space": "bt709",
                               "pix_fmt": "yuv420p", "bits_per_raw_sample": depth, "color_transfer": "unknown"})
    result = inventory.probe_color_metadata(tmp_path / "video.mp4")
    assert result["color_space"] == "bt709"
    for key in ("color_transfer", "color_primaries", "color_range", "bit_depth"):
        assert result[key] is None


def test_no_video(monkeypatch, tmp_path):
    stub_streams(monkeypatch, {"codec_type": "audio"})
    with pytest.raises(ValueError, match="video stream"):
        inventory.probe_color_metadata(tmp_path / "audio.mp4")


def test_inventory_shape_is_unchanged(monkeypatch, tmp_path):
    stub_streams(monkeypatch, {"codec_type": "video", "duration": "1.5", "width": 640, "height": 360,
                               "avg_frame_rate": "30/1", "color_space": "bt709"}, {"codec_type": "audio"})
    assert inventory.probe_video(tmp_path / "video.mp4") == {
        "duration_seconds": 1.5, "width": 640, "height": 360, "fps": "30/1", "has_audio": True,
    }
