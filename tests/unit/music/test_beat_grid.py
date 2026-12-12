"""Fast edits can cut on every beat: the outline sees the beat grid and timing allows one-beat holds."""

from types import SimpleNamespace

import pytest


def music(beat=0.58, start=50.0, count=40):
    beats = [SimpleNamespace(time=round(start + i * beat, 6), accent_score=1.0) for i in range(count)]
    return SimpleNamespace(beats=beats, onsets=[], best_start=start, best_end=start + beat * (count - 1))


def test_the_beat_grid_lists_need_counts_that_land_on_beats():
    from clipflow.planning import beat_grid

    grid = beat_grid(music(), 50.0, 15.0)
    assert grid["beat_seconds"] == 0.58
    assert [(g["every_beats"], g["needs"]) for g in grid["needs_for_cuts_on_beats"]] == [(1, 26), (2, 13), (3, 9), (4, 6)]
    # With the old 0.8 s minimum a one-beat cut could not be timed, so it is not offered.
    assert [g["every_beats"] for g in beat_grid(music(), 50.0, 15.0, min_hold=0.8)["needs_for_cuts_on_beats"]] == [2, 3, 4]
    assert beat_grid(music(count=2), 50.0, 15.0) is None


def test_one_beat_holds_put_every_cut_on_a_beat():
    # 89d6c518: 16 shots in 15 s at 0.58 s beats left 4 cuts off-beat under the 0.8 s minimum.
    from clipflow.planning import CUT_MIN_HOLD_SECONDS, time_ordered_sequence

    song = music()
    beats = {b.time for b in song.beats}
    start, duration = 50.0, 0.58 * 25
    spans = [[(0.0, 3.0)]] * 25
    timing = time_ordered_sequence(song, spans, duration=duration, fixed_start=start, min_hold=CUT_MIN_HOLD_SECONDS)
    assert all(round(t, 6) in beats for t in timing["boundaries"][1:-1])
    with pytest.raises(ValueError):
        time_ordered_sequence(song, spans, duration=duration, fixed_start=start, min_hold=0.8)
