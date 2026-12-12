"""Ordered sequence timing uses musical anchors without exceeding safe source spans."""

import json
from types import SimpleNamespace

import pytest
from tests.helpers.catalog_fixtures import library as library
from tests.integration.editing.test_assemble_outline import candidates as candidates

from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.music.models import PacingSpan


def music():
    return MusicAnalysis(file_path="song.mp3",duration=30,bpm=120,best_start=10,best_end=20,
                         beats=[BeatPoint(time=10+i*.5,strength=.8) for i in range(21)])


def test_slow_motion_extends_source_capacity():
    from clipflow.planning.sequence_timing import time_ordered_sequence

    result = time_ordered_sequence(
        music(),
        [[(100, 101)]],
        duration=3.0,
        fixed_start=10,
        speeds=[0.25],
    )

    clip = result["placements"][0]

    assert clip["source_start"] == 100
    assert clip["source_end"] == pytest.approx(100.75)
    assert clip["timeline_start"] == 10
    assert clip["timeline_end"] == 13
    assert clip["speed"] == 0.25


def test_fast_playback_reduces_source_capacity():
    from clipflow.planning.sequence_timing import time_ordered_sequence

    with pytest.raises(ValueError, match="capacity"):
        time_ordered_sequence(
            music(),
            [[(100, 102)]],
            duration=1.5,
            fixed_start=10,
            speeds=[2.0],
        )


def test_mixed_speeds_preserve_music_boundaries():
    from clipflow.contracts.plan import TimelineClip
    from clipflow.planning.sequence_timing import time_ordered_sequence

    result = time_ordered_sequence(
        music(),
        [[(0, 3)], [(10, 11)], [(20, 22)]],
        duration=6.0,
        fixed_start=10,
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
    from clipflow.planning.sequence_timing import time_ordered_sequence

    spans = [[(0, 3)], [(4, 7)], [(8, 11)]]

    original = time_ordered_sequence(
        music(), spans, duration=4.5
    )

    explicit = time_ordered_sequence(
        music(), spans, duration=4.5,
        speeds=[1.0, 1.0, 1.0],
    )

    assert explicit == original


@pytest.mark.parametrize(
    "speeds",
    [[], [0], [-1], [True], [None], [float("nan")], [1, 2]],
)
def test_invalid_sequence_speeds(speeds):
    from clipflow.planning.sequence_timing import time_ordered_sequence

    with pytest.raises(ValueError, match="Playback speeds"):
        time_ordered_sequence(
            music(),
            [[(0, 3)]],
            duration=2.0,
            speeds=speeds,
        )


def test_ordered_timing_preserves_music_clock_and_measured_capacities():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    result=time_ordered_sequence(music(),[[(0,2)],[(4,6)],[(8,10)]],duration=4.5,min_hold=.8)
    assert result["boundaries"][0]>=10 and result["boundaries"][-1]<=20
    assert result["boundaries"][-1]-result["boundaries"][0]==pytest.approx(4.5)
    assert len(result["placements"])==3
    for p,spans in zip(result["placements"],[[(0,2)],[(4,6)],[(8,10)]]):
        assert spans[0][0]<=p["source_start"]<p["source_end"]<=spans[0][1]
        assert p["timeline_end"]-p["timeline_start"]==pytest.approx(p["source_end"]-p["source_start"])
    assert all(any(abs(t-b.time)<1e-8 for b in music().beats) for t in result["boundaries"][1:-1])


def test_short_ending_and_split_spans_are_not_silently_stretched():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    with pytest.raises(ValueError,match="capacity"):
        time_ordered_sequence(music(),[[(0,3)],[(5,5.333)]],duration=3,min_hold=.8)
    with pytest.raises(ValueError,match="capacity"):
        time_ordered_sequence(music(),[[(0,.5),(.6,1.1)]],duration=1,min_hold=.8)


def test_chapter_budgets_shape_holds_without_changing_shot_order():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    r=time_ordered_sequence(music(),[[(0,3)],[(4,7)],[(8,11)],[(12,15)]],duration=6,
        fixed_start=10,chapter_indices=[0,0,1,1],chapter_durations=[2,4])
    assert r["boundaries"]==pytest.approx([10,11,12,14,16])
    assert [c["actual_duration"] for c in r["chapters"]]==pytest.approx([2,4])
    assert len(r["placements"])==4


def test_global_timing_moves_a_chapter_boundary_to_preserve_the_ending():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    r=time_ordered_sequence(music(),[[(0,2.6)],[(3,5.6)],[(6,7.3)],[(8,9.3)]],duration=6,
        fixed_start=10,chapter_indices=[0,0,1,1],chapter_durations=[3.5,2.5])
    assert [c["actual_duration"] for c in r["chapters"]]==pytest.approx([4,2])
    assert [c["deviation"] for c in r["chapters"]]==pytest.approx([.5,-.5])
    assert r["boundaries"][-1]==16 and len(r["placements"])==4
    assert all(t in {b.time for b in music().beats} for t in r["boundaries"][1:-1])


def test_chapter_contract_cannot_reorder_or_omit_positions():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    for indices,budgets in [([0,1,0],[2,2.5]),([0,0],[2,2.5]),([0,0,1],[1,1])]:
        with pytest.raises(ValueError,match="Chapter"):
            time_ordered_sequence(music(),[[(0,2)],[(3,5)],[(6,8)]],duration=4.5,
                                  chapter_indices=indices,chapter_durations=budgets)


def test_no_music_events_means_explicit_failure():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    m=music().model_copy(update={"beats":[],"onsets":[]})
    with pytest.raises(ValueError,match="music"):
        time_ordered_sequence(m,[[(0,3)],[(4,7)]],duration=4,min_hold=.8)


def test_adaptive_stride_changes_holds_in_the_same_music_window():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    m=music().model_copy(update={"best_end":16})
    spans=(PacingSpan(10,13,"low",4,"longer"),PacingSpan(13,16,"high",2,"shorter"))
    ranges=[[(0,4)],[(5,9)],[(10,14)],[(15,19)]]
    baseline=time_ordered_sequence(m,ranges,duration=6,min_hold=.8,fixed_start=10)
    adaptive=time_ordered_sequence(m,ranges,duration=6,min_hold=.8,fixed_start=10,pacing_spans=spans)
    assert adaptive["boundaries"][0]==10 and adaptive["boundaries"][-1]==16
    assert adaptive["boundaries"]!=baseline["boundaries"]
    holds=[p["timeline_end"]-p["timeline_start"] for p in adaptive["placements"]]
    assert holds[0]>holds[-1]
    assert len(adaptive["pacing_deviations"])==4


def test_adaptive_intent_cannot_exceed_capacity_or_invent_cut_events():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    m=music().model_copy(update={"best_end":14.5})
    spans=(PacingSpan(10,14.5,"low",8,"long holds"),)
    r=time_ordered_sequence(m,[[(0,1.7)],[(3,4.7)],[(6,7.7)]],duration=4.5,
                            fixed_start=10,pacing_spans=spans)
    assert all(p["source_end"]-p["source_start"]<1.7 for p in r["placements"])
    assert all(t in {b.time for b in m.beats} for t in r["boundaries"][1:-1])
    with pytest.raises(ValueError,match="cover"):
        time_ordered_sequence(m,[[(0,5)]],duration=4.5,pacing_spans=spans[:0]+(
            PacingSpan(11,14.5,"low",4,"missing start"),))


def test_locked_shot_keeps_its_exact_off_beat_cuts_and_others_time_around_it():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    spans=[[(0,10)],[(100,110)],[(200,210)]]
    r=time_ordered_sequence(music(),spans,duration=10,fixed_start=10,locked_spans=[None,(13.25,15.1),None])
    # 13.25 and 15.1 fall between beats; only the lock makes them cut points.
    assert r["placements"][1]["timeline_start"]==pytest.approx(13.25)
    assert r["placements"][1]["timeline_end"]==pytest.approx(15.1)
    assert r["placements"][1]["source_start"]==100
    free=time_ordered_sequence(music(),spans,duration=10,fixed_start=10)
    assert 13.25 not in free["boundaries"] and 15.1 not in free["boundaries"]


@pytest.mark.parametrize("locks", [[(None, 13.25), None, None], [None, (13.25, None), None]])
def test_one_locked_boundary_leaves_other_cuts_on_the_music_grid(locks):
    from clipflow.planning.sequence_timing import time_ordered_sequence

    result = time_ordered_sequence(music(), [[(0, 10)], [(10, 20)], [(20, 30)]],
                                   duration=10, fixed_start=10, locked_spans=locks)
    assert result["boundaries"][1] == 13.25
    assert result["boundaries"][2] in {b.time for b in music().beats}


@pytest.mark.parametrize("event_count", [0, 1001])
def test_fixed_boundaries_use_song_time_without_searching_the_grid(event_count):
    from clipflow.planning.sequence_timing import time_ordered_sequence

    track = music().model_copy(update=dict(best_start=1.02, best_end=21.02,
                                          beats=[BeatPoint(time=2 + i / 100) for i in range(event_count)]))
    spans = [[(0, 20)], [(30, 33)]]
    result = time_ordered_sequence(track, spans, duration=20, fixed_start=1.02,
                                   locked_spans=[(None, 19.76308), None])
    assert result["boundaries"] == [1.02, 19.76308, 21.02]
    with pytest.raises(ValueError, match="No music-event assignment"):
        time_ordered_sequence(track, spans, duration=20, fixed_start=1.02,
                              locked_spans=[(None, 16.0), None])
    with pytest.raises(ValueError, match="music"):
        time_ordered_sequence(track, spans, duration=20, fixed_start=1.02)
    with pytest.raises(ValueError, match="No music-event assignment"):
        time_ordered_sequence(track, spans, duration=20, fixed_start=1.02,
                              locked_spans=[(None, 19.76308), (19.9, None)])


@pytest.mark.parametrize("lock", [(None, None), (12,), (None, float("nan")), (False, 12), "12"])
def test_invalid_cut_locks_fail_before_search(lock):
    from clipflow.planning.sequence_timing import time_ordered_sequence

    with pytest.raises(ValueError, match="Locked spans"):
        time_ordered_sequence(music(), [[(0, 10)], [(10, 20)]], duration=10,
                              fixed_start=10, locked_spans=[lock, None])


def test_invalid_or_unfittable_locks_fail_explicitly():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    spans=[[(0,10)],[(100,103)],[(200,210)]]
    for locks in ([None,(13,12),None],[None,(13,14)]):
        with pytest.raises(ValueError,match="Locked spans"):
            time_ordered_sequence(music(),spans,duration=10,fixed_start=10,locked_spans=locks)
    with pytest.raises(ValueError,match="No music-event assignment"):
        time_ordered_sequence(music(),spans,duration=10,fixed_start=10,locked_spans=[None,(12,18),None])


def prepare_timing_sequence(library, candidates):
    from clipflow.application.editing.planning import assemble_outline

    class Provider:
        name, model = "fixture", "timing-assembly"

        def generate(self, request):
            return json.dumps(dict(
                status="ready", proposal_index=0, summary="Supported sequence",
                reasons=[dict(part_index=i, purpose="Show the need", transition_reason="Continue") for i in range(3)],
            ))

    assemble_outline(candidates, library[1], output_path=library[2], provider=Provider(), max_model_dispatches=1)


def test_timing_application_uses_catalog_ranges_and_publishes_plan(library,candidates,tmp_path,monkeypatch):
    from clipflow.application.editing import timing as module
    prepare_timing_sequence(library,candidates)
    audio=tmp_path/"song.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,candidates,**k:
        {str(i):[(c.source_start,c.source_end)] for i,c in enumerate(candidates)})
    monkeypatch.setattr(module,"analyze_music_with_activity",lambda *a,**k:SimpleNamespace(music=music()))
    result=module.time_sequence(library[2],audio,tmp_path/"timed.mp4",catalog_path=library[1],duration=4.5)
    plan=json.loads(open(result["plan"]).read())
    assert len(plan["clips"])==3 and not plan["dialogue_overlays"]
    assert plan["music_end"]-plan["music_start"]==pytest.approx(4.5)
    assert result["model_dispatches"]==0
    with pytest.raises(ValueError,match="unused"):
        module.time_sequence(library[2],audio,tmp_path/"timed.mp4",catalog_path=library[1])


def test_reference_locks_music_excerpt_and_rejects_different_audio(library,candidates,tmp_path,monkeypatch):
    from clipflow.application.editing import timing as module
    prepare_timing_sequence(library,candidates)
    audio=tmp_path/"song.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,candidates,**k:
        {str(i):[(c.source_start,c.source_end)] for i,c in enumerate(candidates)})
    monkeypatch.setattr(module,"analyze_music_with_activity",lambda *a,**k:SimpleNamespace(music=music()))
    baseline=module.time_sequence(library[2],audio,tmp_path/"a.mp4",catalog_path=library[1],duration=4.5)
    comparison=module.time_sequence(library[2],audio,tmp_path/"b.mp4",catalog_path=library[1],duration=4.5,
                                    reference_timing_path=baseline["timing"])
    a=json.loads(open(baseline["plan"]).read()); b=json.loads(open(comparison["plan"]).read())
    assert a["music_start"]==b["music_start"] and a["music_end"]==b["music_end"]
    audio.write_bytes(b"different")
    with pytest.raises(ValueError,match="same sequence"):
        module.time_sequence(library[2],audio,tmp_path/"c.mp4",catalog_path=library[1],duration=4.5,
                             reference_timing_path=baseline["timing"])


def test_cached_pacing_reuses_existing_planner_and_raw_response(tmp_path,monkeypatch):
    from clipflow.application.editing import timing as module
    p=tmp_path/"audio.json"
    p.write_text(json.dumps(dict(identity=dict(requested_start=10,requested_end=20,model="cached"))))
    class Interpretation:
        status="observed"
        provenance=SimpleNamespace(cache_hit=True)
        def model_dump(self,**kwargs): return {"character":"ambient","status":"observed"}
    monkeypatch.setattr(module,"load_music_observation",lambda *a,**k:Interpretation())
    class Provider:
        name,model="fake","pacing"
        calls=0
        def generate(self,request):
            self.calls+=1
            return json.dumps({"parts":[dict(end=20,beat_stride=4,energy="low",reason="Longer holds")]})
    provider=Provider()
    for i in range(2):
        grid,audit=module.cached_sequence_pacing(tmp_path,provider,music(),p,"Portrait",
                                               max_shot_duration=3,scene_count=6)
        assert grid.pacing_spans[0].beat_stride==4
        assert audit["model_dispatches"]==(1 if i==0 else 0)
    assert provider.calls==1
    monkeypatch.setattr(module,"load_music_observation",lambda *a,**k:None)
    with pytest.raises(ValueError,match="valid cached"):
        module.cached_sequence_pacing(tmp_path,provider,music(),p,"Portrait",max_shot_duration=3,scene_count=6)




def test_cached_pacing_repair_has_a_separate_reusable_identity(tmp_path,monkeypatch):
    from clipflow.application.editing import timing as module
    p=tmp_path/"audio.json"
    p.write_text(json.dumps(dict(identity=dict(requested_start=10,requested_end=20,model="cached"))))
    interpretation=SimpleNamespace(status="observed",provenance=SimpleNamespace(cache_hit=True),
                                  model_dump=lambda **k:{"character":"ambient"})
    monkeypatch.setattr(module,"load_music_observation",lambda *a,**k:interpretation)
    class Provider:
        name,model="fake","repair"
        calls=0
        def generate(self,request):
            self.calls+=1
            end=20 if "Repair guidance:" in request.system_prompt else 19
            return json.dumps({"parts":[dict(end=end,beat_stride=4,energy="low",reason="Measured holds")]})
    provider=Provider()
    for expected_calls in (2,0):
        grid,audit=module.cached_sequence_pacing(tmp_path,provider,music(),p,"Portrait",
                                               max_shot_duration=3,scene_count=6)
        assert audit["model_dispatches"]==expected_calls
        assert len(audit["requests"])==2
    assert provider.calls==2


def test_cut_preferences_move_a_cut_from_a_word_to_a_nearby_boundary():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    spans=[[(0,3)],[(4,7)]]
    plain=time_ordered_sequence(music(),spans,duration=4,min_hold=.8,fixed_start=10)
    unchanged=time_ordered_sequence(music(),spans,duration=4,min_hold=.8,fixed_start=10,
                                    avoid_spans=(),preferred_cuts=None)
    assert unchanged==plain
    cut=plain["boundaries"][1]
    moved=time_ordered_sequence(music(),spans,duration=4,min_hold=.8,fixed_start=10,
                                avoid_spans=[(cut-.2,cut+.2,.5)],preferred_cuts={cut+.25:.25})
    assert moved["boundaries"][1]==pytest.approx(cut+.25)
    with pytest.raises(ValueError,match="Cut preferences"):
        time_ordered_sequence(music(),spans,duration=4,fixed_start=10,avoid_spans=[(12,11,.5)])


def visible_timing():
    # Part 0 holds 2 s of a 0-6 s shot, part 1 is a synced line, part 2 holds 1 s of two safe pieces.
    return dict(fps=30, slots=[dict(kind="part", part_index=0), dict(kind="sync", cue_id="a"),
                               dict(kind="part", part_index=1), dict(kind="part", part_index=2)],
                placements=[dict(source_start=0, source_end=2, timeline_start=0, timeline_end=2),
                            dict(source_start=50, source_end=51, timeline_start=2, timeline_end=3),
                            dict(source_start=10, source_end=11, timeline_start=3, timeline_end=4),
                            dict(source_start=20, source_end=21, timeline_start=4, timeline_end=5)])


SPANS = [[(0, 6)], [(10, 14)], [(20, 21.5), (23, 26)]]


@pytest.mark.parametrize("where, expected", [
    ("start", (0, 10, 20)), ("throughout", (0, 10, 20)),
    ("end", (6 - 1 / 30 - 2, 14 - 1 / 30 - 1, 26 - 1 / 30 - 1)),
    ("middle", (2, 11.5, 23)),
])
def test_trims_slide_to_where_verification_saw_the_subject(where, expected):
    from clipflow.planning.sequence_timing import place_where_visible

    timing = visible_timing()
    moved = place_where_visible(timing, SPANS, [where] * 3)
    parts = [p for p, s in zip(moved["placements"], timing["slots"]) if s["kind"] == "part"]
    assert [p["source_start"] for p in parts] == pytest.approx(expected)
    for before, after in zip(timing["placements"], moved["placements"]):
        assert after["timeline_start"] == before["timeline_start"]
        assert after["source_end"] - after["source_start"] == pytest.approx(before["source_end"] - before["source_start"])
    assert moved["placements"][1] == timing["placements"][1]  # the synced line stays on its voice
    assert timing["placements"][0]["source_start"] == 0  # the input is not changed


def test_a_part_cut_into_several_slots_stays_in_place():
    from clipflow.planning.sequence_timing import place_where_visible

    timing = visible_timing()
    timing["slots"][2] = dict(kind="part", part_index=0)
    moved = place_where_visible(timing, SPANS, ["end"] * 3)
    assert moved["placements"][0] == timing["placements"][0]
    assert moved["placements"][2] == timing["placements"][2]


def test_music_only_timing_treats_every_clip_as_its_own_part():
    from clipflow.planning.sequence_timing import place_where_visible

    timing = dict(fps=30, placements=[dict(source_start=0, source_end=2, timeline_start=0, timeline_end=2)])
    moved = place_where_visible(timing, [[(0, 6)]], ["end"])
    assert moved["placements"][0]["source_end"] == pytest.approx(6 - 1 / 30)
    assert "slots" not in moved


def test_a_music_chapter_trims_where_verification_saw_the_subject(library, candidates, tmp_path, monkeypatch):
    from clipflow.application.editing import timing as module

    retrieved = json.loads(candidates.read_text())
    for part in retrieved["parts"]:
        for c in part["candidates"]:
            c["visible"] = "end"
    candidates.write_text(json.dumps(retrieved))
    prepare_timing_sequence(library, candidates)
    assert {s["visible"] for s in json.loads(library[2].read_text())["shots"]} == {"end"}
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"audio")
    monkeypatch.setattr(module, "inspect_visual_sources", lambda ids, candidates, **k:
                        {str(i): [(c.source_start, c.source_end)] for i, c in enumerate(candidates)})
    monkeypatch.setattr(module, "analyze_music_with_activity", lambda *a, **k: SimpleNamespace(music=music()))
    result = module.time_sequence(library[2], audio, tmp_path / "timed.mp4", catalog_path=library[1], duration=4.5)
    shots = json.loads(library[2].read_text())["shots"]
    clips = json.loads(open(result["plan"]).read())["clips"]
    for clip, shot in zip(clips, shots):
        assert clip["source_end"] == pytest.approx(shot["source_end"] - 1 / 30)
    assert any(c["source_start"] > s["source_start"] + 1e-6 for c, s in zip(clips, shots))  # trims really moved


def test_final_hold_gives_the_ending_time_and_leaves_other_cuts_alone():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    spans=[[(0,3)],[(4,7)],[(8,11)],[(12,15)]]
    plain=time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10)
    assert plain==time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10,final_hold=None)
    assert plain["boundaries"]==pytest.approx([10,11,12,13,14])
    ending=time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10,final_hold=1.5)
    holds=[p["timeline_end"]-p["timeline_start"] for p in ending["placements"]]
    assert holds[-1]>=1.5 and sum(holds)==pytest.approx(4)
    assert all(t in {b.time for b in music().beats} for t in ending["boundaries"][1:-1])
    # A last shot too short for the ending still times as without the hold; the caller names it.
    short_spans=[[(0,3)],[(4,7)],[(8,9.1)]]
    short=time_ordered_sequence(music(),short_spans,duration=4,min_hold=.5,fixed_start=10,final_hold=1.5)
    assert short==time_ordered_sequence(music(),short_spans,duration=4,min_hold=.5,fixed_start=10)
    with pytest.raises(ValueError,match="Final hold"):
        time_ordered_sequence(music(),spans,duration=4,fixed_start=10,final_hold=0)


def test_desired_holds_lengthen_the_wished_shot_and_keep_the_order():
    from clipflow.planning.sequence_timing import time_ordered_sequence
    spans=[[(0,3)],[(4,7)],[(8,11)],[(12,15)]]
    even=time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10)
    wished=time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10,holds=[2,2/3,2/3,2/3])
    holds=[p["timeline_end"]-p["timeline_start"] for p in wished["placements"]]
    assert holds[0]>=1.5 and holds[0]>max(holds[1:]) and sum(holds)==pytest.approx(4)
    assert [p["source_start"] for p in wished["placements"]]==[p["source_start"] for p in even["placements"]]
    with pytest.raises(ValueError,match="Desired holds"):
        time_ordered_sequence(music(),spans,duration=4,min_hold=.5,fixed_start=10,holds=[1,1,1])
