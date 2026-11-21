"""Timed assembly: shots are chosen together with the music events their cuts land on."""

from types import SimpleNamespace

import pytest

from clipflow.planning import (
    music_cut_points,
    offbeat_cut_options,
    prepare_assembly_proposals,
    prepare_timed_assembly_proposals,
    time_ordered_sequence,
)


def music(events, start=0.0, end=3.0):
    return SimpleNamespace(best_start=start, best_end=end, onsets=[],
                           beats=[SimpleNamespace(time=t, accent_score=1) for t in events])


def option(sid, capacity):
    return dict(shot_id=sid, capacity=capacity)


# Events at 0, 1.0, 2.1, 3.0: the first cut must hold 1.0 s or 2.1 s.
EVENTS = [0.0, 1.0, 2.1, 3.0]
POINTS = music_cut_points(music(EVENTS), 0.0, 3.0)


def test_cut_points_include_window_edges_and_inner_events_only():
    assert POINTS == [0.0, 1.0, 2.1, 3.0]
    late = music([0.5, 1.0, 9.0], start=0.0, end=10.0)
    assert music_cut_points(late, 0.5, 2.0, extra=(1.5, 4.0)) == [0.5, 1.0, 1.5, 2.0]


def test_timed_search_picks_the_shot_whose_hold_lands_on_an_event():
    # Need 0 can use a 0.9 s shot (no event 0.8-0.9 s away) or a 1.05 s shot (reaches 1.0).
    options = [[option("short", 0.9), option("fits", 1.05)], [option("long", 2.5)]]
    capacity = prepare_assembly_proposals(options, [0, 0], [3.0], duration=3.0, max_proposals=1)
    assert capacity["proposals"][0]["shot_ids"] == ["short", "long"]
    timed = prepare_timed_assembly_proposals(options, [0, 0], [3.0], points=POINTS, duration=3.0)
    assert timed["status"] == "feasible" and [p["shot_ids"] for p in timed["proposals"]] == [["fits", "long"]]
    spans = {"fits": [(0, 1.05 + 1 / 30)], "long": [(10, 12.5 + 1 / 30)]}
    timing = time_ordered_sequence(music(EVENTS), [spans[s] for s in timed["proposals"][0]["shot_ids"]],
                                   duration=3.0, fixed_start=0.0)
    assert timing["boundaries"] == [0.0, 1.0, 3.0]


def test_shots_stay_distinct_and_missing_timing_is_reported():
    shared = [[option("a", 2.5), option("b", 1.05)], [option("a", 2.5)]]
    result = prepare_timed_assembly_proposals(shared, [0, 0], [3.0], points=POINTS, duration=3.0)
    assert [p["shot_ids"] for p in result["proposals"]] == [["b", "a"]]
    nowhere = [[option("x", 0.9)], [option("y", 0.9)], [option("z", 1.5)]]
    result = prepare_timed_assembly_proposals(nowhere, [0, 0, 0], [3.0], points=POINTS, duration=3.0)
    assert result["status"] == "timing_infeasible" and result["proposals"] == []


def test_node_budget_and_invalid_points_are_explicit():
    options = [[option(f"{n}{i}", 1.05) for i in range(3)] for n in "ab"] + [[option("c", 0.9)]]
    result = prepare_timed_assembly_proposals(options, [0, 0, 0], [3.0], points=POINTS, duration=3.0, max_nodes=2)
    assert result["status"] == "search_budget_exhausted" and result["search_budget_exhausted"]
    with pytest.raises(ValueError, match="span exactly"):
        prepare_timed_assembly_proposals(options, [0, 0, 0], [3.0], points=[0.0, 2.0], duration=3.0)


def test_short_footage_reports_capacity_not_timing():
    short = [[option("a", 1.0)], [option("b", 1.0)]]
    result = prepare_timed_assembly_proposals(short, [0, 0], [3.0], points=POINTS, duration=3.0)
    assert result["status"] == "insufficient_capacity"


def test_offbeat_fallback_times_a_set_that_events_alone_cannot():
    # 0.9 s + 2.2 s: no event 0.8-0.9 s after the start, so only an off-beat cut works.
    options = [[option("x", 0.9)], [option("y", 2.2)]]
    strict = prepare_timed_assembly_proposals(options, [0, 0], [3.0], points=POINTS, duration=3.0)
    assert strict["status"] == "timing_infeasible"
    soft = offbeat_cut_options(music(EVENTS), 0.0, 3.0)
    points = music_cut_points(music(EVENTS), 0.0, 3.0, soft["preferred_cuts"])
    found = prepare_timed_assembly_proposals(options, [0, 0], [3.0], points=points, duration=3.0)
    assert [p["shot_ids"] for p in found["proposals"]] == [["x", "y"]]
    spans = [[(0, 0.9 + 1 / 30)], [(10, 12.2 + 1 / 30)]]
    timing = time_ordered_sequence(music(EVENTS), spans, duration=3.0, fixed_start=0.0, **soft)
    assert 0.8 <= timing["boundaries"][1] <= 0.9


def test_offbeat_penalty_keeps_cuts_on_events_when_they_fit():
    spans = [[(0, 1.05 + 1 / 30)], [(10, 12.5 + 1 / 30)]]
    soft = offbeat_cut_options(music(EVENTS), 0.0, 3.0)
    timing = time_ordered_sequence(music(EVENTS), spans, duration=3.0, fixed_start=0.0, **soft)
    assert timing["boundaries"] == [0.0, 1.0, 3.0]


def test_best_scored_timed_set_is_offered_first():
    # Both first shots land on 1.0 s; the search alone would try "plain" first.
    options = [[dict(shot_id="plain", capacity=1.05, score=0.2), dict(shot_id="apt", capacity=1.05, score=0.9)],
               [dict(shot_id="long", capacity=2.5, score=0.5)]]
    result = prepare_timed_assembly_proposals(options, [0, 0], [3.0], points=POINTS, duration=3.0)
    assert [p["shot_ids"] for p in result["proposals"]] == [["apt", "long"], ["plain", "long"]]
