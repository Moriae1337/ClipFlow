"""Ordered sequence timing uses musical anchors without exceeding safe source spans."""


import pytest

from clipflow.core.contracts.sound.music import BeatPoint, MusicAnalysis
from clipflow.editing.cut.sequence_timing import _check_cut_times, time_ordered_sequence


def music():
    return MusicAnalysis(file_path="song.mp3",duration=30,bpm=120,best_start=10,best_end=20,
                         beats=[BeatPoint(time=10+i*.5,strength=.8) for i in range(21)])


def test_mixed_speeds_preserve_music_boundaries():
    from clipflow.core.contracts.plan import TimelineClip

    result = time_ordered_sequence(
        music(),
        [[(0, 3)], [(10, 11)], [(20, 22)]],
        duration=6.0,
        holds=[1.5, 3.0, 1.5],
        speeds=[1.5, 0.25, 1.0],
    )

    assert result["boundaries"] == pytest.approx(
        [10, 11.5, 14.5, 16]
    )

    clips = [
        TimelineClip(asset_path="movie.mp4", **p)
        for p in result["placements"]
    ]

    assert [c.speed for c in clips] == [1.5, 0.25, 1.0]

    assert [
        c.source_end - c.source_start for c in clips
    ] == pytest.approx([2.25, 0.75, 1.5])


def test_normal_speeds_preserve_existing_timing():
    spans = [[(0, 3)], [(4, 7)], [(8, 11)]]

    original = time_ordered_sequence(music(), spans, duration=4.5)
    explicit = time_ordered_sequence(music(), spans, duration=4.5, speeds=[1.0, 1.0, 1.0])

    assert explicit == original


def test_invalid_sequence_speeds():
    with pytest.raises(ValueError, match="Playback speeds"):
        time_ordered_sequence(music(), [[(0, 3)]], duration=2.0, speeds=[None])


def test_ordered_timing_preserves_music_clock_and_measured_capacities():
    result=time_ordered_sequence(music(),[[(0,2)],[(4,6)],[(8,10)]],duration=4.5,min_hold=.8)
    assert result["boundaries"][0]>=10 and result["boundaries"][-1]<=20
    assert result["boundaries"][-1]-result["boundaries"][0]==pytest.approx(4.5)
    assert len(result["placements"])==3
    for p,spans in zip(result["placements"],[[(0,2)],[(4,6)],[(8,10)]]):
        assert spans[0][0]<=p["source_start"]<p["source_end"]<=spans[0][1]
        assert p["timeline_end"]-p["timeline_start"]==pytest.approx(p["source_end"]-p["source_start"])
    assert all(any(abs(t-b.time)<1e-8 for b in music().beats) for t in result["boundaries"][1:-1])


def test_short_ending_and_split_spans_are_not_silently_stretched():
    with pytest.raises(ValueError,match="capacity"):
        time_ordered_sequence(music(),[[(0,3)],[(5,5.333)]],duration=3,min_hold=.8)
    with pytest.raises(ValueError,match="capacity"):
        time_ordered_sequence(music(),[[(0,.5),(.6,1.1)]],duration=1,min_hold=.8)


def test_global_timing_moves_a_chapter_boundary_to_preserve_the_ending():
    r=time_ordered_sequence(music(),[[(0,2.6)],[(3,5.6)],[(6,7.3)],[(8,9.3)]],duration=6,
        chapter_indices=[0,0,1,1],chapter_durations=[3.5,2.5])
    assert [c["actual_duration"] for c in r["chapters"]]==pytest.approx([4,2])
    assert [c["deviation"] for c in r["chapters"]]==pytest.approx([.5,-.5])
    assert r["boundaries"][-1]==16 and len(r["placements"])==4
    assert all(t in {b.time for b in music().beats} for t in r["boundaries"][1:-1])


def test_chapter_contract_cannot_reorder_or_omit_positions():
    for indices,budgets in [([0,1,0],[2,2.5]),([0,0],[2,2.5]),([0,0,1],[1,1])]:
        with pytest.raises(ValueError,match="Chapter"):
            time_ordered_sequence(music(),[[(0,2)],[(3,5)],[(6,8)]],duration=4.5,
                                  chapter_indices=indices,chapter_durations=budgets)


def test_locked_shot_keeps_its_exact_off_beat_cuts_and_others_time_around_it():
    spans=[[(0,10)],[(100,110)],[(200,210)]]
    r=time_ordered_sequence(music(),spans,duration=10,cut_times=[13.25, 15.1])
    # 13.25 and 15.1 fall between beats; only the lock makes them cut points.
    assert r["placements"][1]["timeline_start"]==pytest.approx(13.25)
    assert r["placements"][1]["timeline_end"]==pytest.approx(15.1)
    assert r["placements"][1]["source_start"]==100
    free=time_ordered_sequence(music(),spans,duration=10)
    assert 13.25 not in free["boundaries"] and 15.1 not in free["boundaries"]


def test_one_locked_boundary_leaves_other_cuts_on_the_music_grid():
    result = time_ordered_sequence(music(), [[(0, 10)], [(10, 20)], [(20, 30)]],
                                   duration=10, cut_times=[13.25, None])
    assert result["boundaries"][1] == 13.25
    assert result["boundaries"][2] in {b.time for b in music().beats}


@pytest.mark.parametrize("event_count", [0, 1001])
def test_fixed_boundaries_use_song_time_without_searching_the_grid(event_count):

    track = music().model_copy(update=dict(best_start=1.02, best_end=21.02,
                                          beats=[BeatPoint(time=2 + i / 100) for i in range(event_count)]))
    spans = [[(0, 20)], [(30, 33)]]
    result = time_ordered_sequence(track, spans, duration=20,
                                   cut_times=[19.76308])
    assert result["boundaries"] == [1.02, 19.76308, 21.02]
    with pytest.raises(ValueError, match="No music-event assignment"):
        time_ordered_sequence(track, spans, duration=20,
                              cut_times=[16.0])
    with pytest.raises(ValueError, match="music"):
        time_ordered_sequence(track, spans, duration=20)


def test_desired_holds_lengthen_the_wished_shot_and_keep_the_order():
    spans=[[(0,3)],[(4,7)],[(8,11)],[(12,15)]]
    even=time_ordered_sequence(music(),spans,duration=4,min_hold=.5)
    wished=time_ordered_sequence(music(),spans,duration=4,min_hold=.5,holds=[2,2/3,2/3,2/3])
    holds=[p["timeline_end"]-p["timeline_start"] for p in wished["placements"]]
    assert holds[0]>=1.5 and holds[0]>max(holds[1:]) and sum(holds)==pytest.approx(4)
    assert [p["source_start"] for p in wished["placements"]]==[p["source_start"] for p in even["placements"]]
    with pytest.raises(ValueError,match="Desired holds"):
        time_ordered_sequence(music(),spans,duration=4,min_hold=.5,holds=[1,1,1])


@pytest.mark.parametrize("times", [[6], [None, 9], [7, 6]])
def test_invalid_explicit_cuts_are_rejected(times):
    with pytest.raises(ValueError, match="cut_times"):
        _check_cut_times(times, 3, 5, 4)


def test_trimmed_safe_spans_keep_the_part_the_agent_chose():
    from clipflow.editing.cut.free_cut import trim_safe_spans

    safe = {"a": [(10.0, 16.0)], "b": [(20.0, 22.0), (22.5, 26.0)]}
    trimmed = trim_safe_spans(safe, [dict(shot_id="a", trim=[10.9, 15.1]), dict(shot_id="b", trim=[21.0, 23.0])])
    assert trimmed == {"0": [(10.9, 15.1)], "1": [(21.0, 22.0), (22.5, 23.0)]}
    assert trim_safe_spans(safe, [dict(shot_id="a")]) == {"0": [(10.0, 16.0)]}
