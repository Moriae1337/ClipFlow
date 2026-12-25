from fractions import Fraction

import pytest

from clipflow.core.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap
from clipflow.picture.rendering import mapped_renderer
from clipflow.picture.rendering.frame_decoder import DecodedFrame
from clipflow.picture.rendering.frame_timeline import SourceVideoClock
from clipflow.picture.rendering.mapped_renderer import select_mapped_frames
from tests.helpers.evidence import select_frame
from tests.integration.rendering import test_frame_decoder

source = test_frame_decoder.source


@pytest.mark.parametrize("speed", ["ramp"])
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

        monkeypatch.setattr(mapped_renderer, "decode_frames", decode)
        mapping = TimeMap((TimeKeyframe(0, 0), TimeKeyframe(1, 1)))
        return select_mapped_frames("clip", mapping, 4, SourceVideoClock(Fraction(0))), events

    return install


def test_empty_stream_fails(stream):
    frames, events = stream([])
    with pytest.raises(ValueError, match="No source frames"):
        next(frames)
    assert events == ["closed"]
