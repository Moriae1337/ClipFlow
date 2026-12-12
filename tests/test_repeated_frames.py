"""Verify repeat evidence and optional MCP inspection without touching edit plans."""

import json

import cv2
import numpy as np
import pytest

from clipflow.scenes import inspect_repeated_frames
from clipflow.scenes.refinement.repeated_frames import (
    looks_repeated,
    peak_block_change,
    repeated_frame_report,
)


def frame(value=0):
    return np.full((180, 320, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("x,y", [(0, 0), (9, 9), (153, 82), (317, 177)])
def test_tiny_motion_near_block_boundaries_is_preserved(x, y):
    a, b = frame(), frame()
    b[y : y + 3, x : x + 3, 1] = 16
    assert peak_block_change(a, b) == pytest.approx(144 / 25)
    assert not looks_repeated(a, b)


def test_sparse_noise_is_accepted_but_a_flash_splits_runs():
    a, b = frame(), frame()
    b[::3, ::3] = 1
    assert looks_repeated(a, b)
    report = repeated_frame_report(enumerate([a, b, frame(255), b, a]))
    assert report["candidate_repeats"] == 2
    assert report["runs"] == [dict(first=0, last=1, frames=2), dict(first=3, last=4, frames=2)]


def test_drift_is_measured_from_the_first_frame_not_only_neighbors():
    def samples():
        buffer = frame()
        for i, time in enumerate([0.0, 0.04, 0.12, 0.18]):
            buffer[:, :, 1] = i
            yield time, buffer

    report = repeated_frame_report(samples())
    assert [r["first"] for r in report["runs"]] == [0, 0.12]
    assert report["runs"][-1]["last"] == 0.18


def test_longest_runs_are_reported_in_order_with_complete_counts():
    values = [i * 5 for i in range(21) for _ in range(2)] + [200] * 5
    report = repeated_frame_report((i / 60, frame(v)) for i, v in enumerate(values))
    assert report["run_count"] == 22 and report["omitted_runs"] == 2
    assert len(report["runs"]) == 20 and report["runs"][-1]["frames"] == 5
    assert report["frames_checked"] == 47 and report["candidate_repeats"] == 25


@pytest.mark.parametrize("times", [[], [1], [0, 0], [2, 1], [0, float("nan")]])
def test_bad_samples_are_not_reported_as_clean(times):
    with pytest.raises(ValueError):
        repeated_frame_report((t, frame()) for t in times)


@pytest.mark.parametrize("a,b", [(-1, 0), (1, 1), (0, 31)])
def test_bad_ranges_fail_before_decoding(a, b):
    with pytest.raises(ValueError, match="30 source seconds"):
        inspect_repeated_frames("missing.mp4", a, b)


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


@pytest.mark.parametrize("timestamps", [[0, 41, 108, 210], [0, 41, 41], [0, 41]])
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


def test_mcp_inspection_is_opt_in_and_independent_of_crop(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    pytest.importorskip("mcp")
    import anyio

    import clipflow.catalog as catalog
    import clipflow.scenes as scenes
    from clipflow.application.editing import agent_cut
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    database = SimpleNamespace(get_source_analysis=lambda *args: {"shots": []})
    monkeypatch.setattr(catalog, "SourceCatalog", lambda path: nullcontext(database))
    monkeypatch.setattr(agent_cut, "source_speech", lambda *args: None)
    monkeypatch.setattr(agent_cut, "load_transcript", lambda *args: None)
    (tmp_path / "v.mp4").write_bytes(b"video")
    monkeypatch.setattr(scenes, "create_timed_frame_sheets", lambda *a, **kw: [])
    monkeypatch.setattr(scenes, "find_inner_cuts", lambda *a: [])
    monkeypatch.setattr(agent_cut, "muted_spans", lambda path: [])
    calls = []

    def inspect(path, start, end):
        calls.append((start, end))
        return dict(frames_checked=60)

    monkeypatch.setattr(scenes, "inspect_repeated_frames", inspect)
    server = create_server(EditJobs(Workspace(tmp_path), operations=object()))

    async def query(**options):
        args = dict(video="v.mp4", start=1, end=2, crop=[0, 0, 0.5, 0.5], **options)
        result = await server.call_tool("look_shot", args)
        content = result[0] if isinstance(result, tuple) else result
        return json.loads(content[0].text)

    async def check():
        original = await query()
        assert "repeated_frames" not in original and calls == []
        enriched = await query(inspect_repeats=True)
        assert enriched.pop("repeated_frames") == dict(frames_checked=60)
        assert enriched == original and calls == [(1, 2)]

    anyio.run(check)
