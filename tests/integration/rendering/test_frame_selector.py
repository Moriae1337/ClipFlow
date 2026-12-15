from contextlib import closing
from fractions import Fraction

import pytest

from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap, select_frame
from clipflow.rendering import frame_selector
from clipflow.rendering.frame_decoder import DecodedFrame
from clipflow.rendering.frame_selector import select_mapped_frames
from clipflow.rendering.source_clock import SourceVideoClock
from tests.integration.rendering import test_frame_decoder

source = test_frame_decoder.source


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0, "ramp"])
def test_stream_matches_full_source_selection(source, speed):
    path, clock, times, reference = source
    if speed == "ramp":
        mapping = TimeMap(
            (
                TimeKeyframe(0, 0.25, outgoing=TimeHandle(0.25)),
                TimeKeyframe(1, 1.25, incoming=TimeHandle(1.75)),
            )
        )
        count = 30
    else:
        mapping = TimeMap((TimeKeyframe(0, 0.25), TimeKeyframe(1 / speed, 1.25)))
        count = int(30 / speed)

    indices = [select_frame(times, t).left for t in mapping.sample_frames(count)]
    selected = list(select_mapped_frames(path, mapping, count, clock))
    assert len(selected) == count
    assert [item.frame.pts for item in selected] == [reference[i][0] for i in indices]
    assert [item.timestamp for item in selected] == [times[i] for i in indices]


@pytest.fixture
def stream(monkeypatch):
    def install(stamps):
        events = []

        def decode(path, start, end, clock):
            assert (path, start, end, clock.start_timestamp) == ("clip", 0, 1, 0)
            try:
                for stamp in stamps:
                    events.append(stamp)
                    yield DecodedFrame(stamp, object())
            finally:
                events.append("closed")

        monkeypatch.setattr(frame_selector, "decode_frames", decode)
        mapping = TimeMap((TimeKeyframe(0, 0), TimeKeyframe(1, 1)))
        return select_mapped_frames("clip", mapping, 4, SourceVideoClock(Fraction(0))), events

    return install


@pytest.mark.parametrize(
    "stamps, expected",
    [
        ([0, 0.5, 1], [0, 0, 0.5, 0.5]),
        ([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1], [0, 0.25, 0.5, 0.75]),
        ([0.125], [0.125] * 4),
    ],
)
def test_holds_skips_and_exact_boundaries(stream, stamps, expected):
    frames, events = stream(stamps)
    assert [item.timestamp for item in frames] == expected
    assert events[-1] == "closed"


def test_half_speed_preserves_exact_source_frames(monkeypatch):
    times = [i / 24 for i in range(9, 28)]
    mapping = TimeMap((TimeKeyframe(0, 0.375), TimeKeyframe(1.5, 1.125)))
    frames = (DecodedFrame(t, object()) for t in times)
    monkeypatch.setattr(frame_selector, "decode_frames", lambda *args: frames)
    selected = select_mapped_frames("clip", mapping, 36, SourceVideoClock(Fraction(0)))
    expected = [t for t in times[:-1] for _ in range(2)]
    assert [frame.timestamp for frame in selected] == expected
    assert [times[select_frame(times, t).left] for t in mapping.sample_frames(36)] == expected
    assert select_frame(times, times[8] - 1e-8).left == 7


def test_empty_stream_fails(stream):
    frames, events = stream([])
    with pytest.raises(ValueError, match="No source frames"):
        next(frames)
    assert events == ["closed"]


def test_early_close_stops_after_one_lookahead(stream):
    frames, events = stream([0, 0.25, 0.5, 0.75, 1])
    with closing(frames):
        assert next(frames).timestamp == 0
        assert events == [0, 0.25]
    assert events == [0, 0.25, "closed"]
