"""Block selection: a brief chooses only existing block-map indexes, with one repair."""

import json

import pytest
from tests.integration.editing.test_block_map import indexed  # noqa: F401

from clipflow.application.editing.block_selection import (
    prepare_block_selection_request,
    select_map_blocks,
    validate_block_selection,
)

MAP = dict(format=1, source_id="src", blocks=[
    dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary=f"block {i}", visible_events=[f"event {i}"])
    for i in (0, 8, 56)])


def answer(status="ready", indexes=(56, 8), unmet=()):
    return json.dumps(dict(status=status, selected_block_indexes=list(indexes),
                           unmet_brief_parts=list(unmet), rationale="fits"))


class Provider:
    name, model = "fake", "fake-model"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate(self, request, repair_hint=None):
        self.calls.append((request, repair_hint))
        return self.answers.pop(0)


@pytest.fixture
def block_map(tmp_path):
    path = tmp_path / "map" / "block_map.json"
    path.parent.mkdir()
    path.write_text(json.dumps(MAP), encoding="utf-8")
    return path


def test_request_lists_every_block_as_text_only():
    request = prepare_block_selection_request(MAP, "  Mira's last fight ")
    assert request.scene_cards == [] and request.storyboard["brief"] == "Mira's last fight"
    assert [b["index"] for b in request.storyboard["blocks"]] == [0, 8, 56]
    with pytest.raises(ValueError, match="Brief"):
        prepare_block_selection_request(MAP, " ")


@pytest.mark.parametrize("raw", [answer(indexes=[99]), answer(indexes=[8, 8]), answer(indexes=[]),
                                 answer("insufficient_context", [8]), "not json"])
def test_invalid_answers_are_rejected(raw):
    with pytest.raises(ValueError):
        validate_block_selection(raw, {0, 8, 56})


def test_unmet_parts_survive_and_insufficient_context_is_valid():
    assert validate_block_selection(answer(unmet=["beach by day"]), {8, 56}).unmet_brief_parts == ["beach by day"]
    assert validate_block_selection(answer("insufficient_context", []), {8}).selected_block_indexes == []


def test_selection_writes_sorted_blocks_and_reuses_the_cache(block_map, tmp_path):
    result = select_map_blocks(block_map, "fight", provider=Provider(answer(unmet=["rain"])),
                               output_path=tmp_path / "a.json")
    assert result["selected_block_indexes"] == [8, 56] and result["model_dispatches"] == 1
    report = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert [b["summary"] for b in report["selected_blocks"]] == ["block 8", "block 56"]
    assert report["unmet_brief_parts"] == ["rain"] and report["source_id"] == "src"
    again = select_map_blocks(block_map, "fight", provider=Provider(), output_path=tmp_path / "b.json")
    assert again["model_dispatches"] == 0


def test_one_repair_fixes_an_unknown_index_and_a_second_failure_writes_nothing(block_map, tmp_path):
    provider = Provider(answer(indexes=[99]), answer(indexes=[0]))
    result = select_map_blocks(block_map, "intro", provider=provider, output_path=tmp_path / "r.json")
    assert result["selected_block_indexes"] == [0] and result["model_dispatches"] == 2
    assert provider.calls[0][1] is None and "99" in provider.calls[1][1]
    with pytest.raises(ValueError, match="Unknown"):
        select_map_blocks(block_map, "other", provider=Provider(answer(indexes=[99]), answer(indexes=[98])),
                          output_path=tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def _select(source, database, tmp_path, indexes):
    from tests.integration.editing.test_block_map import ANSWER, FakeProvider

    from clipflow.application.editing.block_map import map_source_blocks

    map_source_blocks(source, database, provider=FakeProvider(ANSWER), output_path=tmp_path / "map.json")
    select_map_blocks(tmp_path / "map.json", "grey", provider=Provider(answer(indexes=indexes)),
                      output_path=tmp_path / "selection.json")
    return tmp_path / "selection.json"


def test_block_shots_follow_source_order_and_skip_short_shots():
    from clipflow.application.editing.block_selection import block_shot_ids

    snapshot = dict(source_id="s", analysis_id="a", shots=[
        dict(shot_id=sid, candidate=dict(source_start=start, source_end=end))
        for sid, start, end in [("c", 61, 62), ("a", 0, 0.5), ("b", 10, 12), ("d", 70, 75)]])
    block_map = dict(source_id="s", analysis_id="a", block_seconds=30)
    assert block_shot_ids(snapshot, block_map, [1, 0], 0.8) == ["b", "c", "d"]
    with pytest.raises(ValueError, match="not in"):
        block_shot_ids(snapshot, block_map, [2], 0.8)
    with pytest.raises(ValueError, match="differs"):
        block_shot_ids(snapshot, {**block_map, "analysis_id": "other"}, [0], 0.8)


def test_selected_blocks_describe_only_their_shots(indexed, tmp_path, monkeypatch):  # noqa: F811
    from clipflow.application.editing.block_selection import describe_selected_blocks
    from clipflow.application.sources import descriptions

    source, database = indexed
    selection = _select(source, database, tmp_path, [2])
    calls = []
    monkeypatch.setattr(descriptions, "describe_source",
                        lambda *a, **k: calls.append((a, k)) or dict(selected=len(k["selected_shot_ids"]), ready=0))
    result = describe_selected_blocks(source, database, selection, provider="p")
    # Block 2 covers 60-90 s: the fixture's last two five-second shots start at 60 and 65.
    assert result["blocks"] == [2] and result["shots"] == 2 and len(calls[0][1]["selected_shot_ids"]) == 2
    assert calls[0][1]["reuse_ready"] is True


def test_insufficient_selection_is_refused_before_any_request(tmp_path):
    from clipflow.application.editing.block_selection import describe_selected_blocks

    path = tmp_path / "selection.json"
    path.write_text(json.dumps(dict(status="insufficient_context", selected_blocks=[])), encoding="utf-8")
    with pytest.raises(ValueError, match="no chosen blocks"):
        describe_selected_blocks(tmp_path / "v.mp4", tmp_path / "c.sqlite3", path, provider="p")


def test_duration_adds_a_capped_source_minimum_and_leaves_plain_requests_unchanged():
    from clipflow.application.editing.block_selection import BLOCK_SELECTION_PROMPT, DURATION_RULE
    sized_map = dict(MAP, block_seconds=30.0)
    plain = prepare_block_selection_request(sized_map, "fight")
    assert plain.system_prompt == BLOCK_SELECTION_PROMPT and "min_source_seconds" not in plain.storyboard
    sized = prepare_block_selection_request(sized_map, "fight", 40)
    assert sized.system_prompt == BLOCK_SELECTION_PROMPT + "\n" + DURATION_RULE
    assert sized.storyboard["duration"] == 40 and sized.storyboard["min_source_seconds"] == 160
    assert prepare_block_selection_request(sized_map, "fight", 200).storyboard["min_source_seconds"] == 360


def test_sized_selection_reports_whether_the_source_is_enough(tmp_path):
    path = tmp_path / "block_map.json"
    path.write_text(json.dumps(dict(MAP, block_seconds=30.0)), encoding="utf-8")
    result = select_map_blocks(path, "fight", provider=Provider(answer()), output_path=tmp_path / "s.json",
                               duration=20)
    assert result["selected_source_seconds"] == 60 and result["min_source_seconds"] == 80
    assert result["enough_source"] is False
    report = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert report["enough_source"] is False and report["duration"] == 20
    with pytest.raises(ValueError, match="Duration"):
        select_map_blocks(path, "fight", provider=Provider(), output_path=tmp_path / "x.json", duration=0)
