"""Offline checks of frame sampling and the read-only MCP interface."""

import base64
import json

import cv2
import numpy as np
import pytest

from clipflow.application.editing.inspection import inspect_frames
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
    try:
        assert writer.isOpened()
        for index in range(10):
            writer.write(np.full((64, 96, 3), index * 25, dtype=np.uint8))
    finally:
        writer.release()
    return path


@pytest.mark.parametrize("times", [[], [0.0] * 17])
def test_count_checked_before_decoding(tmp_path, times):
    with pytest.raises(ValueError, match="1 to 16"):
        inspect_frames(tmp_path / "absent.mp4", times)


@pytest.mark.parametrize("t", [-0.01, 1.0, 2.0, float("nan"), float("inf")])
def test_invalid_video_time(video, t):
    with pytest.raises(ValueError, match="outside video duration"):
        inspect_frames(video, [0.0, t])


def test_sixteen_samples_fit_four_sheets(video):
    result = inspect_frames(video, [0.0, 0.1, 0.2, 0.3] * 4)
    assert len(result["sheets"]) == 4


def test_inspection_stays_in_workspace(video, tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    jobs = EditJobs(Workspace(root))
    try:
        with pytest.raises(ValueError, match="inside the configured workspace"):
            jobs.inspect_frames(str(video), [0.0])
    finally:
        jobs.close()


@pytest.mark.parametrize("generated", [False, True])
def test_mcp_returns_ordered_jpeg_without_indexing(video, tmp_path, generated):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    if generated:
        video.with_suffix(".edit_plan.json").write_text("{}", encoding="utf-8")
    jobs = EditJobs(Workspace(tmp_path))
    times = [0.999, 0.0, 0.36, 0.36]

    async def check():
        server = create_server(jobs)
        result = await server.call_tool("inspect_frames", {"video": video.name, "timestamps": times})
        return list(result[0] if isinstance(result, tuple) else result)

    try:
        parts = anyio.run(check)
    finally:
        jobs.close()
    assert not (tmp_path / ".clipflow-library").exists()
    assert [part.type for part in parts] == ["text", "text", "image"]
    payload = json.loads(parts[0].text)
    visual = payload.pop("visual")
    assert [v["mean_luma_255"] for v in visual] == pytest.approx([225, 0, 100, 100], abs=2)
    assert [v["change_from_previous_sample_255"] for v in visual] == [None, 225, 100, 0]
    assert [v["sample_offset_ms"] for v in visual] == [-99, 0, 40, 40]
    assert payload == {
        "fps": 10,
        "requested_times": times,
        "frame_indices": [9, 0, 4, 4],
        "sampled_times": [0.9, 0, 0.4, 0.4],
    }
    assert parts[2].mimeType == "image/jpeg"
    data = np.frombuffer(base64.b64decode(parts[2].data), dtype=np.uint8)
    sheet = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    height, width = sheet.shape
    centers = sheet[height // 4::height // 2, width // 4::width // 2]
    np.testing.assert_allclose(centers, [[225, 0], [100, 100]], atol=4)


def test_sheet_decoder_falls_back_when_thread_limit_is_unsupported(monkeypatch):
    from unittest.mock import Mock

    from clipflow.scenes.adapters.cards import _sheet_capture

    rejected = Mock()
    rejected.isOpened.return_value = False
    fallback = Mock()
    open_video = Mock(side_effect=[rejected, fallback])
    monkeypatch.setattr(cv2, "CAP_PROP_N_THREADS", 70, raising=False)
    monkeypatch.setattr(cv2, "VideoCapture", open_video)
    assert _sheet_capture("sample.mp4", 4) is fallback
    rejected.release.assert_called_once()
    open_video.assert_called_with("sample.mp4")
