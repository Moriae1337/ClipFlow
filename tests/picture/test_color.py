import json

import numpy as np
import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.rendering import color, stream_info
from clipflow.picture.rendering.color import measure_luma


@pytest.mark.parametrize("depth", [8, 10])
def test_missing_range_preserves_native_codes(tmp_path, monkeypatch, depth):
    stream = {"index": 2, "pix_fmt": "yuv420p" if depth == 8 else "yuv420p10le",
              "start_pts": 20, "time_base": "1/100"}
    monkeypatch.setattr(color, "probe_stream", lambda path: stream)
    raw = np.array([16, 16, 235, 235, 128, 128], dtype="u1" if depth == 8 else "<u2")
    raw = (raw * (1 << (depth - 8))).tobytes()
    calls = []

    def decode(video, tags, target, tick):
        calls.append(target)
        return raw, target, 2, 2

    monkeypatch.setattr(color, "_decode", decode)
    (tmp_path / "sample.mp4").touch()
    result = color.analyze_color(Workspace(tmp_path), "sample.mp4", [0.1, 0.1])
    assert calls == [30]
    assert result["warnings"] and result["metadata"]["bit_depth"] is None
    row = result["frames"][0]
    assert row["luma"]["codes"]["min"] == 16 << (depth - 8)
    assert row["chroma"]["codes"]["mean"] == 0
    assert row["luma"]["nominal_pct"] is row["rgb"] is row["palette"] is None


@pytest.mark.parametrize("depth,low,high", [(8, 16, 235)])
def test_nominal_range(depth, low, high):
    y = np.array([[low - 1, low, high, high + 1]], dtype=np.uint16)
    result = measure_luma(y, bit_depth=depth, color_range="tv")
    assert result["below_pct"] == result["above_pct"] == 25
    levels = result["nominal_pct"]
    assert levels["min"] < 0 and levels["max"] > 100
    assert levels["mean"] == levels["p50"] == 50
    assert levels["p01"] < 0 and levels["p99"] > 100
    endpoints = measure_luma(y[:, 1:3], bit_depth=depth, color_range="tv")["nominal_pct"]
    assert (endpoints["min"], endpoints["max"]) == (0, 100)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(("rotation", "size", "rotated"), [
    (-90, (576, 768), True),
    (180, (768, 576), True),
    (360, (768, 576), False),
])
def test_display_size_accounts_for_pixel_aspect_before_rotation(rotation, size, rotated):
    stream = dict(width=720, height=576, sample_aspect_ratio="16:15", side_data_list=[{}, {"rotation": rotation}])
    assert stream_info.shown_size(stream) == size
    assert stream_info.has_rotation(stream) is rotated
