"""Offline checks of frame sampling and the read-only MCP interface."""

import base64
import json

import cv2
import numpy as np
import pytest

from clipflow.agent import media_tools
from clipflow.agent.jobs import EditJobs
from clipflow.core.workspace import Workspace
from clipflow.editing.review.video_inspection import inspect_frames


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


@pytest.mark.parametrize("times", [[]])
def test_count_checked_before_decoding(tmp_path, times):
    with pytest.raises(ValueError, match="1 to 96"):
        inspect_frames(tmp_path / "absent.mp4", times)


def test_inspection_stays_in_workspace(video, tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    jobs = EditJobs(Workspace(root))
    try:
        with pytest.raises(ValueError, match="inside the configured workspace"):
            media_tools.inspect_frames(jobs.workspace, str(video), [0.0])
    finally:
        jobs.close()


@pytest.mark.parametrize("generated", [False])
def test_mcp_returns_ordered_jpeg_without_indexing(video, tmp_path, generated):
    pytest.importorskip("mcp")
    import anyio

    from tests.helpers.operations_server import create_server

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


def test_sheet_decoder_limits_threads_without_opencv(video, monkeypatch):
    from clipflow.source.scenes import cards

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: pytest.fail("OpenCV video backend used"))
    counts = []
    read = cards.VideoReader.read

    def check_threads(reader):
        counts.append(reader._stream.codec_context.thread_count)
        return read(reader)

    monkeypatch.setattr(cards.VideoReader, "read", check_threads)
    assert cards.create_timed_frame_sheets(str(video), [0.1, 0.3], decoder_threads=2)
    # MJPEG may reduce the requested decoder count to one.
    assert len(counts) == 2 and all(1 <= count <= 2 for count in counts)


def test_many_times_make_one_small_overview(video):
    times = [index % 10 / 10 for index in range(20)]
    result = inspect_frames(video, times)
    assert result["overview"] == 20 and "frame_indices" not in result
    assert len(result["sheets"]) == 1
    sheet = cv2.imdecode(np.frombuffer(result["sheets"][0], np.uint8), cv2.IMREAD_COLOR)
    assert 6 * 208 <= sheet.shape[1] < 6 * 220
    # The second row starts with frame 6 of the brightness ramp.
    row = 4 + 20 + round(64 * 208 / 96)
    assert abs(int(sheet[row + 4 + 20 + 60, 100].mean()) - 150) < 8
    with pytest.raises(ValueError, match="1 to 96"):
        inspect_frames(video, [0.1] * 97)


def test_sparse_overview_matches_serial_order_and_labels(tmp_path):
    from clipflow.source.scenes.cards import create_timed_frame_sheets

    path = str(tmp_path / "sparse.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 1, (96, 64))
    try:
        assert writer.isOpened()
        for index in range(24):
            writer.write(np.full((64, 96, 3), index * 10, dtype=np.uint8))
    finally:
        writer.release()
    times = [float(i * 7 % 17) for i in range(20)]
    labels = [f"Frame {i}" for i in range(len(times))]
    serial = create_timed_frame_sheets(path, times, labels=labels, decoder_threads=1)
    assert create_timed_frame_sheets(path, times, labels=labels) == serial
