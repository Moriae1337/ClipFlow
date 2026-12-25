import json
import shutil
import subprocess
import sys
from bisect import bisect_left
from contextlib import contextmanager
from fractions import Fraction
from types import SimpleNamespace

import pytest

from clipflow.picture.rendering.frame_decoder import decode_frames
from clipflow.picture.rendering.frame_timeline import SourceVideoClock


@pytest.fixture(scope="module", params=["constant", "offset", "variable"])
def source(request, tmp_path_factory):
    av = pytest.importorskip("av")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools required for decoder integration tests")
    path = str(tmp_path_factory.mktemp("frame-decoder") / "source.mp4")
    timing = {"constant": "N", "offset": "N+25", "variable": "N+floor(N/3)"}[request.param]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=2",
            "-vf",
            f"setpts={timing}",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-g",
            "6",
            "-bf",
            "2",
            "-sc_threshold",
            "0",
            path,
        ],
        check=True,
    )
    clock = SourceVideoClock.from_source(path)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "stream=time_base:frame=pts",
                "-of",
                "json",
                path,
            ]
        )
    )
    tick = Fraction(probe["streams"][0]["time_base"])
    pts = [int(frame["pts"]) for frame in probe["frames"]]
    times = [float(t * tick - clock.start_timestamp) for t in pts]
    assert len(times) == 50 and times[0] == 0
    assert (clock.start_timestamp != 0) == (request.param == "offset")
    assert (len({b - a for a, b in zip(pts, pts[1:])}) > 1) == (request.param == "variable")
    with av.open(path) as container:
        reference = [(frame.pts, frame.to_ndarray().tobytes()) for frame in container.decode(video=0)]
    assert [t for t, _ in reference] == pts
    return path, clock, times, reference


@pytest.mark.parametrize("position", ["between"])
def test_seek_matches_sequential_frames_and_ffprobe(source, position):
    path, clock, times, reference = source
    start = {"start": 0, "key": times[18], "between": (times[20] + times[21]) / 2}[position]
    end = times[30] if position == "key" else (times[30] + times[31]) / 2
    expected = slice(max(0, bisect_left(times, start) - 1), bisect_left(times, end) + 1)
    decoded = list(decode_frames(path, start, end, clock))
    assert [(item.frame.pts, item.frame.to_ndarray().tobytes()) for item in decoded] == reference[expected]
    assert [item.timestamp for item in decoded] == pytest.approx(times[expected], abs=1e-6)


def test_missing_optional_decoder(monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(RuntimeError, match="Reinstall ClipFlow"):
        list(decode_frames("missing.mp4", 0, 1, SourceVideoClock(Fraction(0))))


def mock_source(monkeypatch, pts, seek=None):
    events = []
    tick = Fraction(1, 25)

    def decode(stream):
        for t in pts:
            events.append(t)
            yield SimpleNamespace(pts=t, time_base=tick)

    @contextmanager
    def open_source(path):
        try:
            streams = SimpleNamespace(video=[SimpleNamespace(time_base=tick)])
            yield SimpleNamespace(streams=streams, decode=decode, seek=seek)
        finally:
            events.append("closed")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_source))
    return events


def test_seek_retries_when_first_frame_is_already_at_start(monkeypatch):
    pts = []
    seeks = []

    def seek(offset, *, stream, backward):
        assert backward
        seeks.append(offset)
        pts[:] = [25, 26] if len(seeks) == 1 else [23, 24, 25, 26]

    mock_source(monkeypatch, pts, seek)
    frames = list(decode_frames("mock", 1, 1.04, SourceVideoClock(Fraction(0))))
    assert len(seeks) == 2 and seeks[1] < seeks[0]
    assert [item.frame.pts for item in frames] == [24, 25, 26]
