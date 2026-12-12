"""A song's voice lines go to the chapters that hold their blocks, in story order, or are named when they cannot."""

import json

import pytest

from clipflow.application.editing import map_outline as module
from clipflow.application.editing.map_outline import (
    choose_episode_blocks,
    keep_placeable_lines,
    key_event_blocks,
    place_voice_lines,
)
from tests.integration.editing.test_block_map import indexed  # noqa: F401
from tests.integration.editing.test_episode_outline import BLOCK_MAP, BUSY, EPISODES, WIDE, selection
from tests.integration.editing.test_map_outline import Provider, answer, chapter, mapped as mapped


def line(cue, block, start=0.0, seconds=3.0):
    return dict(cue_id=cue, text=f"{cue} text", block_index=block, source_start=start, source_end=start + seconds)


def chapters(*blocks, duration=20.0):
    return [dict(index=i, block_indexes=list(b), duration=duration) for i, b in enumerate(blocks)]


def test_each_line_goes_to_the_chapter_of_its_block():
    planned = chapters([0, 1], [2, 3])
    place_voice_lines(planned, [line("a", 1), line("b", 2), line("c", 3)])
    assert [[l["cue_id"] for l in c["voice_lines"]] for c in planned] == [["a"], ["b", "c"]]


@pytest.mark.parametrize("lines, duration, message", [
    ([line("a", 5)], 20.0, r"Line a \(block 5\) is in no chapter"),
    ([line("a", 2), line("b", 0)], 20.0, "keep lines in story order"),
    ([line("a", 0, seconds=12.0), line("b", 1, seconds=10.0)], 20.0, "lines last 22.0 s"),
])
def test_lines_the_plan_cannot_hold_are_named(lines, duration, message):
    with pytest.raises(ValueError, match=message):
        place_voice_lines(chapters([0, 1], [2, 3], duration=duration), lines)


def test_only_the_lines_that_fit_are_kept_after_repair():
    planned = chapters([0, 1], [2, 3])
    unplaced = keep_placeable_lines(planned, [line("a", 2), line("b", 0), line("c", 5), line("d", 3)])
    assert [l["cue_id"] for l in unplaced] == ["b", "c"]
    assert [[l["cue_id"] for l in c["voice_lines"]] for c in planned] == [[], ["a", "d"]]


def test_block_choice_inside_episodes_keeps_the_line_blocks(tmp_path):
    footage = {0: dict(shots=40, seconds=40.0), 1: dict(shots=60, seconds=40.0),
               2: dict(shots=40, seconds=40.0)}
    blocks, _ = choose_episode_blocks(WIDE, BLOCK_MAP, footage, EPISODES["episodes"], "b",
                                      provider=Provider(selection(2)), cache_root=tmp_path, keep=[0])
    assert blocks == [0, 2]
    # The code fallback also keeps them first.
    assert key_event_blocks([0, 1, 2], EPISODES["episodes"], [0, 1], BUSY, keep=[0])[0] == 0


def outline(mapped, tmp_path, provider, lines, name):
    block_map, audio, database = mapped
    result = module.outline_map(block_map, audio, database, "grey", provider=provider,
                                output_dir=tmp_path / name, voice_lines=lines)
    return result, json.loads((tmp_path / name / "map_outline.json").read_text(encoding="utf-8"))


def test_the_plan_request_lists_the_lines_and_chapters_carry_them(mapped, tmp_path):
    provider = Provider(answer(chapter(22, [0], "intro"), chapter(45, [2, 1], "fight")))
    result, report = outline(mapped, tmp_path, provider, [line("a", 0), line("b", 2)], "v")
    request = provider.calls[0][0]
    assert request.storyboard["voice_lines"] == [dict(cue_id="a", text="a text", block_index=0, seconds=3.0),
                                                 dict(cue_id="b", text="b text", block_index=2, seconds=3.0)]
    assert "voice_lines" in request.system_prompt
    assert [[l["cue_id"] for l in c["voice_lines"]] for c in report["chapters"]] == [["a"], ["b"]]
    assert report["unplaced_voice_lines"] == []
    selection_file = json.loads(open(result["chapters"][1], encoding="utf-8").read())
    assert [l["cue_id"] for l in selection_file["voice_lines"]] == ["b"]


def test_a_line_outside_the_plan_gets_one_repair_then_is_named(mapped, tmp_path):
    plan = answer(chapter(22, [0], "intro"), chapter(45, [2, 1], "fight"))
    provider = Provider(plan, plan)
    result, report = outline(mapped, tmp_path, provider, [line("a", 0), line("z", 3)], "u")
    assert "Line z (block 3) is in no chapter" in provider.calls[1][1]
    # The song is still planned; only the line no chapter holds is left out.
    assert result["status"] == "ready" and [l["cue_id"] for l in report["unplaced_voice_lines"]] == ["z"]
    assert [l["cue_id"] for l in report["chapters"][0]["voice_lines"]] == ["a"]


def test_without_lines_the_request_is_unchanged(mapped, tmp_path):
    provider = Provider(answer(chapter(22, [0], "intro"), chapter(45, [2, 1], "fight")))
    _, report = outline(mapped, tmp_path, provider, None, "n")
    assert "voice_lines" not in provider.calls[0][0].storyboard
    assert "voice_lines" not in provider.calls[0][0].system_prompt
    assert "unplaced_voice_lines" not in report and "voice_lines" not in report["chapters"][0]
