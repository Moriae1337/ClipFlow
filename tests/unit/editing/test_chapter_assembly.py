"""Chapter assembly keeps distinct sources, finite capacities and all chapters."""

import pytest


def test_capacity_search_does_not_keep_a_short_greedy_candidate():
    from clipflow.planning.chapter_assembly import prepare_assembly_proposals
    choices=[[dict(shot_id="a",capacity=1),dict(shot_id="b",capacity=3)],
             [dict(shot_id="a",capacity=1),dict(shot_id="c",capacity=3)]]
    r=prepare_assembly_proposals(choices,[0,1],[3,3],duration=5)
    assert r["status"]=="feasible"
    assert r["proposals"][0]["shot_ids"]==["b","c"]
    assert sum(r["proposals"][0]["chapter_durations"])==pytest.approx(5)


def test_budgets_are_redistributed_without_discarding_chapters():
    from clipflow.planning.chapter_assembly import allocate_chapter_durations
    budgets=allocate_chapter_durations([10,10],[1,1],[6,16],20)
    assert budgets==pytest.approx([6,14])
    with pytest.raises(ValueError):
        allocate_chapter_durations([10,10],[1,1],[6,10],20)


def test_search_budget_exhaustion_is_not_reported_as_insufficient_footage():
    from clipflow.planning.chapter_assembly import prepare_assembly_proposals
    choices=[[dict(shot_id="a",capacity=3)],[dict(shot_id="b",capacity=3)]]
    r=prepare_assembly_proposals(choices,[0,1],[2,2],duration=4,max_nodes=1)
    assert r["status"]=="search_budget_exhausted" and not r["proposals"]
    r=prepare_assembly_proposals([choices[0],choices[0]],[0,1],[2,2],duration=4)
    assert r["status"]=="insufficient_capacity"


def test_multiple_needs_share_a_chapter_but_never_a_shot():
    from clipflow.planning.chapter_assembly import prepare_assembly_proposals
    options=[[dict(shot_id=str(i),capacity=2)] for i in range(3)]
    r=prepare_assembly_proposals(options,[0,0,1],[3,1.5],duration=4.5)
    assert r["proposals"][0]["chapter_durations"]==pytest.approx([3,1.5])
    assert len(set(r["proposals"][0]["shot_ids"]))==3


def test_best_timed_path_prefers_the_better_scored_shot_over_the_longer_one():
    from clipflow.planning.chapter_assembly import best_timed_path
    options=[[dict(shot_id="A",capacity=1,score=0.9),dict(shot_id="B",capacity=2,score=0.7)],
             [dict(shot_id="C",capacity=2,score=0.95),dict(shot_id="D",capacity=3,score=0.6)],
             [dict(shot_id="E",capacity=1,score=0.8),dict(shot_id="F",capacity=2,score=0.85)]]
    assert best_timed_path(options,[0,2,4,6],min_hold=0.8)==["B","C","F"]
    assert best_timed_path(options[:1],[0,2,4,6],min_hold=0.8) is None


def test_exact_distinct_capacity_reports_short_footage_without_searching():
    from clipflow.planning.chapter_assembly import prepare_assembly_proposals
    options=[[dict(shot_id="x",capacity=2)],[dict(shot_id="x",capacity=2),dict(shot_id="y",capacity=1)]]
    r=prepare_assembly_proposals(options,[0,0],[3.5],duration=3.5)
    assert r["status"]=="insufficient_capacity" and r["visited_nodes"]==0
    assert r["max_distinct_capacity"]==pytest.approx(3)
