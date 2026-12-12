"""Editing stage boundaries preserve ordering, evidence gates and independent ownership."""

import copy
import subprocess
import sys

import pytest


def test_normal_retrieval_does_not_import_preview_workflows():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.application.editing.retrieval import retrieve_outline
assert 'clipflow.rendering' not in sys.modules
""",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_confirmed_assembly_candidates_keep_order_without_mutating_reports():
    from clipflow.application.editing.validation import confirmed_assembly_candidates

    parts = [dict(part_index=0, purpose="Open"), dict(part_index=1, purpose="Close")]
    retrieved = dict(
        retrieval_pool=[dict(shot_id="b"), dict(shot_id="a")],
        parts=[
            dict(
                parts[0],
                candidates=[dict(shot_id="b", verdict="confirmed"), dict(shot_id="a", verdict="rejected")],
                verified_shot_ids=["b"],
            ),
            dict(parts[1], candidates=[dict(shot_id="a", verdict="confirmed")], verified_shot_ids=["a"]),
        ],
    )
    original = copy.deepcopy(retrieved)
    pool, groups, ids = confirmed_assembly_candidates(retrieved, parts, {"a", "b"})
    assert list(pool) == ["b", "a"] and groups == [["b"], ["a"]] and ids == ["b", "a"]
    assert retrieved == original
    retrieved["parts"][0]["verified_shot_ids"] = ["a"]
    with pytest.raises(ValueError, match="confirmed"):
        confirmed_assembly_candidates(retrieved, parts, {"a", "b"})


def test_assembly_selection_validates_positions_and_declines_without_filler():
    from clipflow.application.editing.models import AssemblyDecision
    from clipflow.application.editing.validation import validate_assembly_selection

    declined = AssemblyDecision(
        status="insufficient_context", proposal_index=None, summary="No supported ending", reasons=[]
    )
    assert validate_assembly_selection(declined, 3, 2) == "needs_revision"
    ready = AssemblyDecision(status="ready", proposal_index=0, summary="Portrait", reasons=[])
    with pytest.raises(ValueError, match="every position"):
        validate_assembly_selection(ready, 3, 2)


def test_timed_assembly_validation_preserves_canonical_parts_and_failure_priority():
    from clipflow.application.editing.validation import timed_assembly_options

    report = dict(
        summary="Portrait",
        target_duration=2,
        chapters=[
            dict(
                purpose="Portrait",
                duration_budget_seconds=2,
                needs=[dict(purpose="Open", visual_query="Man", supporting_shot_ids=["a"])],
            )
        ],
        parts=[
            dict(
                part_index=0,
                chapter_index=0,
                need_index=0,
                chapter_purpose="Portrait",
                purpose="Open",
                visual_query="Man",
                supporting_shot_ids=["a"],
            )
        ],
        shots=[dict(chapter_index=0)],
        chapter_durations=[2],
        min_hold=0.8,
    )
    original = copy.deepcopy(report)
    assert timed_assembly_options(report, {"a"}, 2) == dict(
        chapter_indices=[0], chapter_durations=[2], min_hold=0.8
    )
    assert report == original
    report["parts"][0]["purpose"] = "Invented"
    report["chapter_durations"] = [-1]
    with pytest.raises(ValueError, match="retain every chapter"):
        timed_assembly_options(report, {"a"}, 2)
