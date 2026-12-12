"""Episode maps: neighbouring blocks group into story episodes, page by page, without gaps."""

import json

import pytest
from tests.integration.editing.test_block_map import indexed  # noqa: F401

from clipflow.application.editing import episode_map as module
from clipflow.application.editing.episode_map import (
    episode_pages,
    prepare_episode_request,
    validate_episode_page,
)

BLOCKS = [dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary=f"Kai fights in block {i}",
               visible_events=[f"event {i}"], uncertainty="") for i in range(30)]
ORDER = [b["index"] for b in BLOCKS]
BY_INDEX = {b["index"]: b for b in BLOCKS}
BLOCKS[3]["summary"] = "Mira arrives"


def episode(last, events=None, characters=(), title="part"):
    return dict(title=title, summary=f"{title} summary", last_block=last,
                key_events=[dict(block=b, event="seen") for b in (events or [last])], characters=list(characters))


def page(*episodes, continues=False):
    return json.dumps(dict(continues_previous=continues, episodes=list(episodes)))


def test_pages_split_blocks_in_order_and_the_request_carries_the_previous_episode():
    pages = episode_pages(list(range(75)))
    assert [len(p) for p in pages] == [60, 15] and pages[1][0] == 60
    previous = dict(title="t", summary="s", first_block=0, last_block=4, key_events=[], characters=[])
    request = prepare_episode_request(BLOCKS[5:10], {5: dict(shots=3, seconds=4.0)}, previous)
    board = request.storyboard
    assert board["stage"] == "episode_map" and board["target_episodes"] == 1 and not request.scene_cards
    assert board["previous_episode"] == dict(title="t", summary="s", first_block=0, last_block=4)
    assert board["blocks"][0]["usable_shots"] == 3 and board["blocks"][1]["usable_seconds"] == 0.0
    assert "previous_episode" not in prepare_episode_request(BLOCKS[:5], {}, None).storyboard


def test_valid_page_has_no_gaps_and_keeps_grounded_names():
    continues, found = validate_episode_page(
        page(episode(2), episode(5, [3, 4], ["mira", "Kai"])), BLOCKS[:6], ORDER, BY_INDEX, None)
    assert not continues
    assert [(e["first_block"], e["last_block"]) for e in found] == [(0, 2), (3, 5)]
    assert found[1]["block_indexes"] == [3, 4, 5] and found[1]["characters"] == ["mira", "Kai"]


@pytest.mark.parametrize("answer, message", [
    (page(episode(4), episode(2), episode(5)), "increase"),
    (page(episode(2), episode(9)), "not a block of this page"),
    (page(episode(2), episode(4)), "must end at block 5"),
    (page(episode(5, [7])), "lie outside"),
    (page(episode(5, characters=["Mentor"])), "not named"),
    (page(episode(5), continues=True), "first page"),
    (json.dumps(dict(continues_previous=False, episodes=[])), "Invalid episode page"),
])
def test_invalid_pages_are_rejected(answer, message):
    with pytest.raises(ValueError, match=message):
        validate_episode_page(answer, BLOCKS[:6], ORDER, BY_INDEX, None)


def test_spans_count_map_blocks_including_a_continued_episode():
    with pytest.raises(ValueError, match="spans 13 blocks"):
        validate_episode_page(page(episode(12)), BLOCKS[:13], ORDER, BY_INDEX, None)
    previous = dict(title="t", summary="s", first_block=0, last_block=7, block_indexes=list(range(8)),
                    key_events=[dict(block=1, event="seen")], characters=["Kai"])
    with pytest.raises(ValueError, match="with the previous episode"):
        validate_episode_page(page(episode(12), continues=True), BLOCKS[8:13], ORDER, BY_INDEX, previous)
    continues, found = validate_episode_page(
        page(episode(9, [1, 9], ["Mira"]), episode(12), continues=True), BLOCKS[8:13], ORDER, BY_INDEX, previous)
    assert continues and found[0]["block_indexes"] == list(range(10))
    assert found[0]["key_events"] == [dict(block=1, event="seen"), dict(block=9, event="seen")]
    assert found[0]["characters"] == ["Kai", "Mira"] and found[1]["first_block"] == 10


class Provider:
    name, model = "fake", "episode-model"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate(self, request, repair_hint=None):
        self.calls.append((request, repair_hint))
        return self.answers.pop(0)


@pytest.fixture
def mapped(indexed, tmp_path):  # noqa: F811
    from tests.integration.editing.test_block_map import ANSWER, FakeProvider

    from clipflow.application.editing.block_map import map_source_blocks

    source, database = indexed
    (tmp_path / "map").mkdir()
    map_source_blocks(source, database, provider=FakeProvider(ANSWER), output_path=tmp_path / "map" / "map.json")
    return tmp_path / "map" / "map.json", database


def test_pages_merge_a_continued_episode_and_reuse_the_cache(mapped, tmp_path, monkeypatch):
    block_map, database = mapped
    monkeypatch.setattr(module, "EPISODE_PAGE_BLOCKS", 2)
    provider = Provider(page(episode(0, title="open"), episode(1, title="fade")),
                        page(episode(2, title="whole fade"), continues=True))
    result = module.map_episodes(block_map, database, provider=provider, output_dir=tmp_path / "a")
    assert result["episodes"] == 2 and result["model_dispatches"] == 2
    assert provider.calls[1][0].storyboard["previous_episode"]["title"] == "fade"
    report = json.loads((tmp_path / "a" / "episode_map.json").read_text(encoding="utf-8"))
    assert [(e["index"], e["title"], e["block_indexes"]) for e in report["episodes"]] == [
        (0, "open", [0]), (1, "whole fade", [1, 2])]
    second = report["episodes"][1]
    assert (second["start"], second["end"]) == (30.0, 90.0) and second["usable_shots"] == 8
    assert report["block_map_sha256"] and report["recipe"] == "episode-map-v1"
    again = module.map_episodes(block_map, database, provider=Provider(), output_dir=tmp_path / "b")
    assert again["model_dispatches"] == 0
    with pytest.raises(ValueError, match="exists"):
        module.map_episodes(block_map, database, provider=Provider(), output_dir=tmp_path / "a")


def test_one_repair_per_page_then_failure_writes_nothing(mapped, tmp_path):
    block_map, database = mapped
    provider = Provider(page(episode(1)), page(episode(2)))
    result = module.map_episodes(block_map, database, provider=provider, output_dir=tmp_path / "r")
    assert result["model_dispatches"] == 2 and "must end at block 2" in provider.calls[1][1]
    bad = Provider(page(episode(1), episode(9)), page(episode(1), episode(8)))
    bad.model = "other-model"
    with pytest.raises(ValueError, match="not a block"):
        module.map_episodes(block_map, database, provider=bad, output_dir=tmp_path / "f")
    assert not (tmp_path / "f").exists()
