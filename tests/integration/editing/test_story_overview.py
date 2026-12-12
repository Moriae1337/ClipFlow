"""Voice stories read the whole source: every block while it fits, else every episode plus the blocks that matter."""

import pytest

from clipflow.application.editing.story_overview import story_overview
from clipflow.dialogue.story.sequences import OVERVIEW_BLOCKS_CHARS, prepare_sequence_request


def block_map(count, summary="s" * 300, uncertainty="u" * 200):
    return dict(source_id="src", analysis_id="an", blocks=[
        dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary=summary, uncertainty=uncertainty, shot_count=20)
        for i in range(count)])


EPISODES = dict(episodes=[
    dict(index=i, title=f"Part {i}", summary="e" * 300, first_block=i * 10, last_block=i * 10 + 9,
         start=i * 300.0, end=i * 300.0 + 300) for i in range(8)])


def report():
    return dict(source_id="src", transcript=dict(file_path="v.mp4", language="en", duration=2400.0,
                                                 segments=[dict(text="Line.", start=1300.0, end=1302.0)]),
                moments=[dict(option=dict(cue_id="c0", source_id="src", text="Line.", source_start=1300.0,
                                          source_end=1302.0, segment_indexes=[0]),
                              meaning="m", context_status="standalone", context_segment_indexes=[],
                              context_explanation="Clear.")])


def test_a_24_minute_source_sends_all_48_blocks_with_their_uncertainty():
    overview = story_overview(block_map(48))
    assert len(overview["blocks"]) == 48 and "uncertainty" in overview["blocks"][0]
    # The old cap stopped at 32 blocks; the size limit lets the whole episode through.
    assert prepare_sequence_request(report(), "brief", overview_context=overview).storyboard["version"] == 4


def test_a_long_source_sends_every_episode_and_the_blocks_of_candidate_lines():
    overview = story_overview(block_map(80), EPISODES, focus_seconds=[1300.0])
    ids = [b["block_id"] for b in overview["blocks"]]
    assert [i for i in ids if i.startswith("episode")] == [f"episode-{i}" for i in range(8)]
    assert "block-43" in ids and len(ids) == 9
    # The line's block reads right after its episode, in source order.
    assert ids.index("block-43") == ids.index("episode-4") + 1
    prepare_sequence_request(report(), "brief", overview_context=overview)


def test_without_episodes_an_even_spread_still_covers_the_whole_source():
    overview = story_overview(block_map(120), focus_seconds=[1300.0])
    starts = [b["start"] for b in overview["blocks"]]
    assert starts[0] == 0.0 and max(starts) > 3000 and 1290.0 in starts
    prepare_sequence_request(report(), "brief", overview_context=overview)


def test_oversized_overview_blocks_are_named():
    big = story_overview(block_map(200), limit=10 ** 6)
    with pytest.raises(ValueError, match=f"exceed {OVERVIEW_BLOCKS_CHARS} characters"):
        prepare_sequence_request(report(), "brief", overview_context=big)
