"""Model proposals are advisory; local timing, coverage and provenance remain authoritative."""

import json

import pytest

from clipflow.planning.library_fusion import apply_library_fusion, build_library_context
from tests.integration.catalog.test_library_cut_planning import scene


def context(candidates, frames=90, share=0.5, queries=("person",)):
    for c in candidates:
        c["evidence"] = dict(
            sha256="a" * 64,
            source_range=[c["candidate"]["source_start"], c["candidate"]["source_end"]],
            sample_times=[c["candidate"]["source_start"] + 0.5],
        )
    return build_library_context(
        candidates,
        queries=queries,
        brief="A concise story",
        frames=frames,
        fps=30,
        max_source_share=share,
        coverage={},
        search_truncated=False,
    )


def proposal(ctx, ids, durations):
    return json.dumps(
        dict(
            context_id=ctx["context_id"],
            status="ready",
            summary="Evidence-based proposal",
            clips=[
                dict(
                    shot_id=s, duration_seconds=d, purpose="Show supplied scene", transition_reason="Continue"
                )
                for s, d in zip(ids, durations)
            ],
        )
    )


def test_fractional_budgets_preserve_order_and_exact_total():
    candidates = [scene("a", 0), scene("b", 0)]
    ctx = context(candidates, frames=61)
    _, (plan, selected) = apply_library_fusion(
        proposal(ctx, ["b-0", "a-0"], [61 / 60, 61 / 60]), ctx, candidates, "/music.wav"
    )
    assert [c["shot_id"] for c in selected] == ["b-0", "a-0"]
    assert [c["frames"] for c in selected] == [31, 30]
    assert plan.clips[-1].timeline_end == 61 / 30


def test_source_cap_applies_to_sum_of_multiple_distinct_shots():
    candidates = [scene("a", 0), scene("a", 1, 5, 10), scene("b", 0)]
    ctx = context(candidates)
    with pytest.raises(ValueError, match="source frame cap"):
        apply_library_fusion(proposal(ctx, ["a-0", "a-1", "b-0"], [1, 1, 1]), ctx, candidates, "/music.wav")


def test_original_candidate_overlap_is_rejected_even_with_different_ids():
    candidates = [scene("a", 0), scene("a", 1, 1, 6), scene("b", 0)]
    ctx = context(candidates, share=1)
    with pytest.raises(ValueError, match="overlapping"):
        apply_library_fusion(proposal(ctx, ["a-0", "a-1", "b-0"], [1, 1, 1]), ctx, candidates, "/music.wav")


def test_query_coverage_cannot_be_claimed_by_the_model():
    candidates = [scene("a", 0, queries=(0,)), scene("b", 0, queries=(1,))]
    ctx = context(candidates, frames=60, share=1, queries=("red", "blue"))
    with pytest.raises(ValueError, match="every query"):
        apply_library_fusion(proposal(ctx, ["a-0"], [2]), ctx, candidates, "/music.wav")


def test_context_size_budget_is_explicit():
    candidates = [scene("a", 0)]
    candidates[0]["description"] = {"subject": "x" * (129 * 1024)}
    with pytest.raises(ValueError, match="128 KiB"):
        context(candidates)
