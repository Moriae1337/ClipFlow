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


def test_short_footage_repeats_shots_instead_of_failing():
    # Live d46c: the blocks ran out of shots 0.8 s before the chapter's end and the whole song failed.
    result = plan(end=40.0)
    assert result.clips[0].timeline_start == 10.0 and result.clips[-1].timeline_end == 40.0
    for a, b in zip(result.clips, result.clips[1:]):
        assert a.timeline_end == b.timeline_start
    starts = [c.source_start for c in result.clips]
    assert len(starts) > len(set(starts))


def test_blocks_without_usable_shots_are_a_clear_error():
    empty = dict(selected_blocks=[dict(start=200, end=230)])
    with pytest.raises(ValueError, match="cannot fill 10-17 s"):
        fallback_chapter_plan(SNAPSHOT, empty, MUSIC, 10.0, 17.0, "v.mp4", "song.mp3")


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


def test_fallback_lines_play_whole_in_story_order_on_beats():
    from clipflow.application.editing.fallback import place_fallback_voice

    # Live cf04: two fallback chapters played music only and lost 4 of 8 lines.
    footage = plan(end=30.0)
    voiced = place_fallback_voice(footage, [("a.wav", 0.0, 3.3), ("b.wav", 0.5, 9.2)], MUSIC)
    lines = voiced.dialogue_overlays
    assert [o.asset_path for o in lines] == ["a.wav", "b.wav"]
    beats = {10 + 0.5 * k for k in range(40)}
    assert all(o.timeline_start in beats for o in lines)
    assert lines[0].timeline_start + 3.3 < lines[1].timeline_start
    assert lines[1].timeline_start + 8.7 <= 30.0
    assert voiced.clips == footage.clips


def test_a_line_that_no_longer_fits_is_left_out_not_cut():
    from clipflow.application.editing.fallback import place_fallback_voice

    voiced = place_fallback_voice(plan(), [("a.wav", 0.0, 4.0), ("b.wav", 0.0, 4.0)], MUSIC)
    assert voiced.dialogue_overlays == []
    voiced = place_fallback_voice(plan(), [("a.wav", 0.0, 4.0)], MUSIC)
    assert [(o.source_start, o.source_end) for o in voiced.dialogue_overlays] == [(0.0, 4.0)]
