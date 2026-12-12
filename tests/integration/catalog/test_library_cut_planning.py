"""Frame accounting and source fairness are independent of native decoding."""

from collections import Counter

import pytest

from clipflow.planning.library_cut import plan_library_cut


def scene(source, index, start=0, end=5, queries=(0,)):
    return dict(
        source_id=source,
        shot_id=f"{source}-{index}",
        analysis_id="analysis",
        analysis_version="test",
        description_key=[f"{source}-{index}", "r", "e"],
        queries=list(queries),
        safe_span=(start + 0.1, end - 0.1),
        description={},
        candidate=dict(
            file_path=f"/{source}.mp4", source_start=start, source_end=end, peak_motion_time=(start + end) / 2
        ),
    )


@pytest.mark.parametrize("frames,fps", [(31, 30), (101, 24), (241, 60)])
def test_exact_frames_safe_trims_and_quantized_source_cap(frames, fps):
    result = plan_library_cut(
        [scene("a", 0), scene("b", 0)],
        query_count=1,
        music_path="/music.wav",
        total_frames=frames,
        fps=fps,
        max_source_share=0.5,
    )
    assert result is not None
    plan, selected = result
    assert sum(c["frames"] for c in selected) == frames
    assert max(Counter({c["source_id"]: c["frames"] for c in selected}).values()) <= (frames + 1) // 2
    assert plan.clips[0].timeline_start == 0
    assert plan.clips[-1].timeline_end == frames / fps
    for c in selected:
        assert c["safe_span"][0] <= c["source_start"] < c["source_end"] <= c["safe_span"][1]
        assert c["source_end"] - c["source_start"] == pytest.approx(c["frames"] / fps)


def test_overlapping_candidates_cannot_be_reused_as_distinct_footage():
    candidates = [scene("a", 0, 0, 5, (0,)), scene("a", 1, 1, 6, (1,)), scene("b", 0)]
    result = plan_library_cut(
        candidates, query_count=2, music_path="/music.wav", total_frames=120, fps=30, max_source_share=0.75
    )
    assert result is not None
    # Rare query 1 reserves a-1; query 0 must use b, not overlapping a-0.
    assert {c["shot_id"] for c in result[1]} == {"a-1", "b-0"}


def test_every_query_has_a_distinct_anchor_when_required():
    candidates = [scene("a", 0, queries=(0,)), scene("b", 0, queries=(1,))]
    result = plan_library_cut(
        candidates, query_count=2, music_path="/music.wav", total_frames=120, fps=30, max_source_share=0.5
    )
    assert result is not None
    assert {q for c in result[1] for q in c["queries"]} == {0, 1}
