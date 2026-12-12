"""Episode outlines: a song becomes chapters over disjoint episodes, each holding its episodes' blocks."""

import json

import pytest

from clipflow.application.editing.map_outline import (
    choose_episode_blocks,
    prepare_episode_outline_request,
    prepare_map_outline_request,
    validate_episode_outline,
)
from tests.integration.editing.test_block_map import indexed as indexed
from tests.integration.editing.test_map_outline import MAP, mapped as mapped

EPISODES = dict(episodes=[
    dict(index=0, first_block=0, last_block=1, start=0.0, end=60.0, title="Arrival", summary="They arrive.",
         key_events=[dict(block=1, event="A door opens.")], characters=["Mira"]),
    dict(index=1, first_block=2, last_block=2, start=60.0, end=90.0, title="Fight", summary="They fight.",
         key_events=[dict(block=2, event="A punch lands.")], characters=[]),
    dict(index=2, first_block=3, last_block=3, start=90.0, end=120.0, title="Aftermath", summary="Quiet.",
         key_events=[dict(block=3, event="Smoke clears.")], characters=[]),
])
FOOTAGE = {0: dict(shots=20, seconds=12.0), 1: dict(shots=30, seconds=12.0), 2: dict(shots=90, seconds=40.0),
           3: dict(shots=70, seconds=60.0)}
MUSIC = dict(song_seconds=45.0, bpm=128.0, chapter_count=2, energy=[])


def chapter(end, episodes, title="beat"):
    return dict(title=title, purpose=f"{title} purpose", music_end=end, episode_indexes=list(episodes))


def answer(*chapters):
    return json.dumps(dict(status="ready", summary="story", chapters=list(chapters), unmet_brief_parts=[]))


def test_the_request_shows_episodes_with_their_footage_and_no_blocks():
    request = prepare_episode_outline_request(EPISODES, FOOTAGE, "Night city", MUSIC)
    board = request.storyboard
    assert "blocks" not in board and board["recipe"] == "map-outline-v4"
    first = board["episodes"][0]
    assert first["title"] == "Arrival" and first["key_events"] == ["A door opens."]
    assert (first["usable_shots"], first["usable_seconds"]) == (50, 24.0)
    assert "episode indexes" in request.system_prompt


def test_chapters_take_every_block_of_their_episodes():
    _, chapters = validate_episode_outline(answer(chapter(22, [0]), chapter(45, [1, 2])), EPISODES, FOOTAGE,
                                           45.0, 2, beats=[])
    assert [c["block_indexes"] for c in chapters] == [[0, 1], [2, 3]]
    assert [c["episode_indexes"] for c in chapters] == [[0], [1, 2]]


def test_many_usable_shots_are_left_to_block_choice_inside_episodes():
    # 160 usable shots would stop a block outline; block choice inside the episodes trims them later.
    _, chapters = validate_episode_outline(answer(chapter(22, [0]), chapter(45, [1, 2])), EPISODES, FOOTAGE,
                                           45.0, 2, beats=[])
    assert sum(FOOTAGE[b]["shots"] for b in chapters[1]["block_indexes"]) > 100


def test_a_montage_chapter_may_span_many_episodes():
    many = dict(episodes=[dict(EPISODES["episodes"][0], index=i, first_block=i, last_block=i) for i in range(5)])
    footage = {i: dict(shots=10, seconds=20.0) for i in range(5)}
    _, chapters = validate_episode_outline(answer(chapter(20, [0, 1, 2, 3]), chapter(40, [4])), many, footage,
                                           40.0, 2, beats=[])
    assert chapters[0]["episode_indexes"] == [0, 1, 2, 3]
    assert "montage" in prepare_episode_outline_request(EPISODES, FOOTAGE, "x", MUSIC).system_prompt


@pytest.mark.parametrize("raw, message", [
    (answer(chapter(22, [0]), chapter(45, [5])), "unknown episode indexes"),
    (answer(chapter(22, [0, 0]), chapter(45, [1])), "must not repeat"),
    (answer(chapter(22, [0, 1]), chapter(45, [1])), "an episode belongs to one chapter"),
    (answer(chapter(45, [0, 1, 2])), "exactly 2 chapters"),
])
def test_invalid_episode_outlines_are_named(raw, message):
    with pytest.raises(ValueError, match=message):
        validate_episode_outline(raw, EPISODES, FOOTAGE, 45.0, 2, beats=[])


def test_thin_episodes_ask_for_a_relevant_episode():
    with pytest.raises(ValueError, match="add a relevant episode"):
        validate_episode_outline(answer(chapter(30, [0]), chapter(45, [2])), EPISODES, FOOTAGE, 45.0, 2, beats=[])


def test_the_block_outline_request_is_unchanged():
    board = prepare_map_outline_request(MAP, FOOTAGE, "x", MUSIC).storyboard
    assert board["recipe"] == "map-outline-v3" and "episodes" not in board


BLOCK_MAP = dict(source_id="src", analysis_id="a", block_seconds=30.0, blocks=[
    dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary=f"block {i}", visible_events=[f"event {i}"])
    for i in range(4)])
BUSY = {0: dict(shots=60, seconds=40.0), 1: dict(shots=60, seconds=40.0), 2: dict(shots=60, seconds=40.0),
        3: dict(shots=60, seconds=40.0)}
WIDE = dict(index=0, title="x", purpose="the fight", duration=20.0, block_indexes=[0, 1, 2], episode_indexes=[0, 1])


def selection(*indexes):
    return json.dumps(dict(status="ready", selected_block_indexes=list(indexes), unmet_brief_parts=[],
                           rationale="fits"))


def test_episode_blocks_that_fit_are_all_kept_without_a_request(tmp_path):
    from tests.integration.editing.test_map_outline import Provider

    provider = Provider()
    kept = choose_episode_blocks(dict(WIDE, block_indexes=[0, 1]), BLOCK_MAP, FOOTAGE, EPISODES["episodes"], "b",
                                 provider=provider, cache_root=tmp_path)
    assert kept == ([0, 1], 0) and not provider.calls


def test_too_many_shots_ask_the_model_and_send_an_oversized_choice_back(tmp_path):
    from tests.integration.editing.test_map_outline import Provider

    provider = Provider(selection(0, 1), selection(2))
    blocks, spent = choose_episode_blocks(WIDE, BLOCK_MAP, BUSY, EPISODES["episodes"], "b",
                                          provider=provider, cache_root=tmp_path)
    assert (blocks, spent) == ([2], 2)
    request, hint = provider.calls[1]
    assert [b["index"] for b in request.storyboard["blocks"]] == [0, 1, 2] and "keep at most 100" in hint


def test_two_bad_choices_fall_back_to_key_event_blocks(tmp_path):
    from tests.integration.editing.test_map_outline import Provider

    provider = Provider(selection(9), selection(0, 1, 2))
    blocks, _ = choose_episode_blocks(WIDE, BLOCK_MAP, BUSY, EPISODES["episodes"], "b",
                                      provider=provider, cache_root=tmp_path)
    # Episode 0's key event is block 1, episode 1's is block 2: the first fits, the second would pass 100.
    assert blocks == [1]


def test_a_song_outline_over_episodes_writes_chapters_with_their_episodes(mapped, tmp_path):
    from tests.integration.editing.test_map_outline import Provider

    from clipflow.application.editing import map_outline as module

    block_map, audio, database = mapped
    source = json.loads(block_map.read_text(encoding="utf-8"))
    episodes = tmp_path / "episode_map.json"
    episodes.write_text(json.dumps(dict(source_id=source["source_id"], analysis_id=source["analysis_id"], episodes=[
        dict(EPISODES["episodes"][0], first_block=0, last_block=0),
        dict(EPISODES["episodes"][1], first_block=1, last_block=2)])), encoding="utf-8")
    provider = Provider(answer(chapter(22, [0], "intro"), chapter(45, [1], "fight")))
    result = module.outline_map(block_map, audio, database, "grey", provider=provider, output_dir=tmp_path / "e",
                                episode_map_path=episodes)
    report = json.loads((tmp_path / "e" / "map_outline.json").read_text(encoding="utf-8"))
    assert result["model_dispatches"] == 1 and report["recipe"] == "map-outline-v4"
    assert [c["episode_indexes"] for c in report["chapters"]] == [[0], [1]]
    assert report["chapters"][1]["block_indexes"] == [1, 2]
    assert "episodes" in provider.calls[0][0].storyboard
