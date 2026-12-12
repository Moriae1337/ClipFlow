"""Check event placement in source, song and chapter preview time."""

import pytest

from clipflow.application.editing.event_alignment import align_events


def place(events, speed=1.0, spans=None):
    clip = dict(source_start=10, source_end=10 + speed, speed=speed, timeline_start=6, timeline_end=7)
    timing = dict(timing=dict(fps=30), safe_spans={"0": spans or [[10, 15]]})
    return align_events([clip], events, timing, 5)


@pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
def test_align_at_rounded_preview_frame(speed):
    event = dict(clip=0, source_event=12, target_beat=6.493)
    clips, report = place([event], speed)
    assert clips[0] == dict(source_start=12 - 0.5 * speed, source_end=12 + 0.5 * speed,
                            speed=speed, timeline_start=6, timeline_end=7)
    assert report[0] == dict(event, preview_frame=45, fps=30, planned_song_time=6.5, offset_ms=7)


@pytest.mark.parametrize("change", [
    {"clip": True}, {"clip": -1}, {"clip": 1}, {"source_event": float("nan")},
    {"source_event": False}, {"target_beat": float("inf")}, {"target_beat": 7},
    {"target_beat": 6.999}, {"extra": 1},
])
def test_invalid_event(change):
    with pytest.raises(ValueError):
        place([dict(dict(clip=0, source_event=12, target_beat=6.5), **change)])


def test_reject_duplicates_and_respect_separate_spans_and_frame_margin():
    event = dict(clip=0, source_event=12, target_beat=6.5)
    with pytest.raises(ValueError, match="only one event"):
        place([event, event])
    for spans in [[[10, 12], [12, 15]], [[10, 12.51]], [[11.6, 15]]]:
        with pytest.raises(ValueError, match="needs source"):
            place([event], spans=spans)
    assert place([event], spans=[[10, 11], [11.5, 12.6]])[0][0]["source_start"] == 11.5
