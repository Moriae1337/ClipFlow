"""Verify repeat evidence and optional MCP inspection without touching edit plans."""


import cv2
import numpy as np
import pytest

from clipflow.source.scenes.repeated_frames import (
    inspect_repeated_frames,
    looks_repeated,
    peak_block_change,
    repeated_frame_report,
)


def frame(value=0):
    return np.full((180, 320, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("x,y", [(317, 177)])
def test_tiny_motion_near_block_boundaries_is_preserved(x, y):
    a, b = frame(), frame()
    b[y : y + 3, x : x + 3, 1] = 16
    assert peak_block_change(a, b) == pytest.approx(144 / 25)
    assert not looks_repeated(a, b)


def test_longest_runs_are_reported_in_order_with_complete_counts():
    values = [i * 5 for i in range(21) for _ in range(2)] + [200] * 5
    report = repeated_frame_report((i / 60, frame(v)) for i, v in enumerate(values))
    assert report["run_count"] == 22 and report["omitted_runs"] == 2
    assert len(report["runs"]) == 20 and report["runs"][-1]["frames"] == 5
    assert report["frames_checked"] == 47 and report["candidate_repeats"] == 25


def test_real_decode_keeps_half_open_source_clock(tmp_path):
    path = str(tmp_path / "test.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
    assert writer.isOpened()
    try:
        for v in [0] * 5 + [100] * 4 + [255] * 3:
            writer.write(frame(v))
    finally:
        writer.release()
    report = inspect_repeated_frames(path, 0.4, 0.9)
    assert report["frames_checked"] == 5
    assert report["runs"] == [dict(first=0.5, last=0.8, frames=4)]


@pytest.mark.parametrize("timestamps", [[0, 41, 41], [0, 41]])
def test_decoder_uses_real_timestamps_and_releases_on_failure(monkeypatch, timestamps):
    class Capture:
        pos = 0
        released = False

        def isOpened(self):
            return True

        def read(self):
            if self.pos == len(timestamps):
                return False, None
            self.pos += 1
            return True, frame()

        def get(self, prop):
            return {
                cv2.CAP_PROP_POS_MSEC: timestamps[self.pos - 1],
                cv2.CAP_PROP_FRAME_COUNT: 4,
                cv2.CAP_PROP_POS_FRAMES: self.pos,
            }[prop]

        def release(self):
            self.released = True

    cap = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    if len(timestamps) == 4:
        report = inspect_repeated_frames("v.mp4", 0.04, 0.2)
        assert report["runs"] == [dict(first=0.041, last=0.108, frames=2)]
    else:
        with pytest.raises(ValueError, match="timestamps|Incomplete"):
            inspect_repeated_frames("v.mp4", 0, 0.2)
    assert cap.released
