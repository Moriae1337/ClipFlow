"""Fallback chapters lay selected-block shots on the beat so a song is never cut."""

from types import SimpleNamespace

import pytest

from clipflow.application.editing.fallback import fallback_chapter_plan


def shot(start, end):
    return dict(candidate=dict(source_start=start, source_end=end))


SNAPSHOT = dict(shots=[shot(0, 3), shot(3, 3.5), shot(3.5, 7), shot(7, 11), shot(40, 44), shot(100, 110)])
SELECTION = dict(selected_blocks=[dict(start=0, end=30), dict(start=30, end=60)])
MUSIC = SimpleNamespace(beats=[SimpleNamespace(time=10 + 0.5 * k) for k in range(40)], onsets=[])


def plan(start=10.0, end=17.0, used=(), music=MUSIC):
    return fallback_chapter_plan(SNAPSHOT, SELECTION, music, start, end, "v.mp4", "song.mp3", used=used)


def test_selected_shots_fill_the_chapter_on_beats_without_gaps():
    result = plan()
    assert (result.music_start, result.music_end) == (10.0, 17.0)
    assert result.clips[0].timeline_start == 10.0 and result.clips[-1].timeline_end == 17.0
    for a, b in zip(result.clips, result.clips[1:]):
        assert a.timeline_end == b.timeline_start
    beats = {10 + 0.5 * k for k in range(40)}
    assert all(c.timeline_end in beats | {17.0} for c in result.clips)
    # Too short for a hold, or outside the selected blocks: never placed.
    assert all(c.source_start not in (3, 100) for c in result.clips)
    assert all(c.source_end - c.source_start <= 4 for c in result.clips)


def test_shots_other_chapters_placed_wait_until_fresh_ones_run_out():
    result = plan(used=[(0, 3)])
    assert result.clips[0].source_start == 3.5


def test_too_little_footage_is_a_clear_error():
    with pytest.raises(ValueError, match="cannot fill 10-40 s"):
        plan(end=40.0)


def test_onsets_then_quiet_music_still_fill_a_beatless_outro():
    # Music3: no beats after 182.8 s, so its last chapter could not be filled from beats alone.
    music = SimpleNamespace(beats=[SimpleNamespace(time=t) for t in (11.0, 12.0)],
                            onsets=[SimpleNamespace(time=14.5)])
    result = plan(end=20.0, music=music)
    cuts = [c.timeline_end for c in result.clips]
    assert cuts[-1] == 20.0
    assert 12.0 in cuts and 14.5 in cuts
    # Off the music only once nothing is ahead: after the last onset.
    assert all(c in (11.0, 12.0, 14.5) for c in cuts if c < 14.5)
