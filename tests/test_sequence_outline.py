"""Long edits retain chapter identity without tying chapters to single shots."""

import copy
import json

import pytest
from tests.catalog_fixtures import library

from clipflow.interfaces.commands import providers as command_providers


def payload(ids):
    return dict(status="ready",summary="A portrait in two chapters",chapters=[
        dict(purpose="Introduce the subject",duration_budget_seconds=2,needs=[
            dict(purpose="Show presence",visual_query="Blond man",supporting_shot_ids=[ids[0]]),
            dict(purpose="Show gesture",visual_query="Raised hand",supporting_shot_ids=[ids[1]])]),
        dict(purpose="Close the portrait",duration_budget_seconds=3,needs=[
            dict(purpose="Return to the subject",visual_query="Blond man",supporting_shot_ids=[ids[2]])])])


# The fake model names the payload's subjects, as a fresh outline must.
FOCUS=["Blond man","Raised hand"]


def test_normalized_chapters_keep_multiple_needs_and_source_links():
    from clipflow.application.editing.validation import validate_sequence_outline
    original=payload(["a","b","c"])
    saved=copy.deepcopy(original)
    outline,parts=validate_sequence_outline(json.dumps(original),{"a","b","c"},40,2)
    assert [c.duration_budget_seconds for c in outline.chapters]==pytest.approx([16,24])
    assert original==saved
    assert len(parts)==3
    assert [p["chapter_index"] for p in parts]==[0,0,1]
    assert [p["part_index"] for p in parts]==[0,1,2]
    assert parts[1]["supporting_shot_ids"]==["b"]


def test_unknown_ids_and_inconsistent_status_are_not_accepted():
    from clipflow.application.editing.validation import validate_sequence_outline
    for changed in (payload(["a","unknown","c"]),dict(payload(["a","b","c"]),status="insufficient_context")):
        with pytest.raises(ValueError):
            validate_sequence_outline(json.dumps(changed),{"a","b","c"},40,2)
    outline,parts=validate_sequence_outline(json.dumps(dict(status="insufficient_context",summary="Not enough evidence",chapters=[])),set(),40,2)
    assert not outline.chapters and not parts


def test_prepare_only_does_not_dispatch_or_claim_a_generated_story(library):
    from clipflow.application.editing.planning import outline_source
    class Forbidden:
        def generate(self,request): raise AssertionError("No API is authorized")
    r=outline_source(library[0],library[1],theme="Portrait",output_path=library[2],duration=40,
                     chapter_count=2,prepare_only=True,provider=Forbidden())
    prepared=json.loads(library[2].read_text())
    assert r["status"]=="prepared" and r["model_dispatches"]==0
    assert prepared["capacity"]["ready_shots"]==3
    assert prepared["capacity"]["ready_raw_seconds"]==pytest.approx(6)
    assert prepared["capacity"]["raw_capacity_below_target"]
    assert len(prepared["request"]["scenes"])==3
    assert not prepared.get("shots") and not prepared.get("chapters")


def test_generated_outline_uses_cached_text_request_and_preserves_chapters(library):
    from clipflow.application.editing.planning import outline_source
    class Provider:
        name,model="fake","outline"
        calls=0
        def generate(self,request):
            self.calls+=1
            assert not request.scene_cards  # the fixture's source is not a readable video
            return json.dumps(dict(payload([s["shot_id"] for s in request.storyboard["scenes"]]),focus=FOCUS))
    p=Provider()
    for i in range(2):
        output=library[2].with_name(f"outline-{i}.json")
        r=outline_source(library[0],library[1],theme="Portrait",output_path=output,duration=4,
                         chapter_count=2,provider=p)
        report=json.loads(output.read_text())
        assert r["model_dispatches"]==(1 if i==0 else 0)
        assert len(report["chapters"])==2 and len(report["parts"])==3
    assert p.calls==1


def test_the_model_sees_short_shot_ids_and_the_report_keeps_catalog_ids(library):
    from clipflow.application.editing.planning import outline_source
    ids=[s["shot_id"] for s in library[3]["shots"]]

    class Provider:
        name,model="fake","short-ids"
        def __init__(self,*answers): self.answers,self.hints=list(answers),[]
        def generate(self,request,repair_hint=None):
            assert [s["shot_id"] for s in request.storyboard["scenes"]][:3]==["s1","s2","s3"]
            self.hints.append(repair_hint)
            return json.dumps(dict(payload(self.answers.pop(0)),focus=FOCUS))

    output=library[2].with_name("short.json")
    outline_source(library[0],library[1],theme="Portrait",output_path=output,duration=4,
                   chapter_count=2,provider=Provider(["s1","s2","s3"]))
    report=json.loads(output.read_text())
    assert [p["supporting_shot_ids"] for p in report["parts"]]==[[ids[0]],[ids[1]],[ids[2]]]
    # A mistyped ID is asked once more with a hint naming the valid range.
    repaired=Provider(["s1","s2","s999"],["s1","s2","s3"])
    r=outline_source(library[0],library[1],theme="Repaired",output_path=library[2].with_name("fixed.json"),
                     duration=4,chapter_count=2,provider=repaired)
    assert r["model_dispatches"]==2 and repaired.hints[0] is None and "s1 to s" in repaired.hints[1]
    with pytest.raises(ValueError,match="catalog shot IDs"):
        outline_source(library[0],library[1],theme="Unknown",output_path=library[2].with_name("bad.json"),
                       duration=4,chapter_count=2,provider=Provider(["s1","s2","s999"],["s999","s2","s3"]))


def test_an_outline_without_focus_after_its_repair_is_planned_without_the_focus_check(library):
    # Live 4157 ch2: the agent left focus out twice and the hint spoke of shot IDs; the chapter was lost.
    from clipflow.application.editing.planning import outline_source

    class Provider:
        name,model="fake","no-focus"
        def __init__(self): self.hints=[]
        def generate(self,request,repair_hint=None):
            self.hints.append(repair_hint)
            return json.dumps(payload(["s1","s2","s3"]))

    p=Provider()
    output=library[2].with_name("no-focus.json")
    r=outline_source(library[0],library[1],theme="Focusless",output_path=output,duration=4,
                     chapter_count=2,provider=p)
    assert r["status"]=="ready" and r["model_dispatches"]==2
    assert "must name its focus" in p.hints[1] and "shot_id" not in p.hints[1]
    assert json.loads(output.read_text())["focus"]==[]


def test_insufficient_raw_material_stops_before_model_dispatch(library):
    from clipflow.application.editing.planning import outline_source
    class Forbidden:
        def generate(self,request): raise AssertionError("Known capacity shortage should not incur a call")
    result=outline_source(library[0],library[1],theme="Portrait",output_path=library[2],duration=40,
                          chapter_count=2,provider=Forbidden())
    assert result["status"]=="insufficient_context" and result["model_dispatches"]==0


@pytest.mark.parametrize("change",[
    lambda p:p["chapters"].pop(),
    lambda p:p["chapters"][0].update(duration_budget_seconds=0),
    lambda p:p["chapters"][0]["needs"][0].update(visual_query=" ".join(f"word{i}" for i in range(30))),
])
def test_invalid_chapter_contracts_are_rejected(change):
    from clipflow.application.editing.validation import validate_sequence_outline
    p=payload(["a","b","c"])
    change(p)
    with pytest.raises(ValueError):
        validate_sequence_outline(json.dumps(p),{"a","b","c"},40,2)


def test_shot_scope_limits_the_outline_and_is_recorded_for_retrieval(library):
    from clipflow.application.editing.planning import outline_source
    ids=[s["shot_id"] for s in library[3]["shots"]]
    outline_source(library[0],library[1],theme="Portrait",output_path=library[2],duration=40,
                   chapter_count=2,prepare_only=True,shot_scope=[ids[2],ids[0]])
    prepared=json.loads(library[2].read_text())
    assert [s["shot_id"] for s in prepared["request"]["scenes"]]==[ids[0],ids[2]]
    assert prepared["capacity"]["total_shots"]==2 and prepared["shot_scope"]==sorted([ids[0],ids[2]])
    unscoped=library[2].with_name("unscoped.json")
    outline_source(library[0],library[1],theme="Portrait",output_path=unscoped,duration=40,
                   chapter_count=2,prepare_only=True)
    assert "shot_scope" not in json.loads(unscoped.read_text())
    for bad in (["missing"],[],ids[0]):
        with pytest.raises(ValueError,match="Shot scope"):
            outline_source(library[0],library[1],theme="Portrait",output_path=library[2].with_name("x.json"),
                           duration=40,chapter_count=2,prepare_only=True,shot_scope=bad)


def test_a_beat_grid_reaches_the_outline_request_only_when_given(library):
    from clipflow.application.editing.planning import outline_source
    grid=dict(beat_seconds=0.58,needs_for_cuts_on_beats=[dict(every_beats=1,needs=26)],note="n")
    outline_source(library[0],library[1],theme="Portrait",output_path=library[2],duration=15,
                   chapter_count=1,prepare_only=True,beat_grid=grid)
    assert json.loads(library[2].read_text())["request"]["music"]==grid
    plain=library[2].with_name("plain.json")
    outline_source(library[0],library[1],theme="Portrait",output_path=plain,duration=15,
                   chapter_count=1,prepare_only=True)
    # Without a fixed music window the request, and so its cache key, stays as before.
    assert "music" not in json.loads(plain.read_text())["request"]


def test_every_need_shows_the_focus_unless_marked_context():
    from clipflow.application.editing.validation import validate_sequence_outline
    focused = dict(payload(["a","b","c"]), focus=["Blond man"])
    with pytest.raises(ValueError, match="Part 1: visual_query names no focus"):
        validate_sequence_outline(json.dumps(focused),{"a","b","c"},40,2)
    focused["chapters"][0]["needs"][1]["context"] = True
    _, parts = validate_sequence_outline(json.dumps(focused),{"a","b","c"},40,2)
    assert [p.get("context") for p in parts] == [None, True, None]


def test_context_needs_stay_few_and_no_focus_checks_nothing():
    from clipflow.application.editing.validation import validate_sequence_outline
    crowded = dict(payload(["a","b","c"]), focus=["Blond man"])
    for need in crowded["chapters"][0]["needs"]:
        need["context"] = True
    with pytest.raises(ValueError, match="keep context needs few"):
        validate_sequence_outline(json.dumps(crowded),{"a","b","c"},40,2)
    validate_sequence_outline(json.dumps(payload(["a","b","c"])),{"a","b","c"},40,2)


def test_outline_and_verification_prompts_carry_the_sieve():
    from clipflow.application.editing.dialogue_timing import VOICE_OUTLINE_PROMPT
    from clipflow.application.editing.prompts import OUTLINE_PROMPT
    from clipflow.scenes.vlm import SEARCH_VERIFICATION_PROMPT
    assert "Name in focus" in OUTLINE_PROMPT and "Name in focus" in VOICE_OUTLINE_PROMPT
    assert "main subject must itself be clearly visible" in SEARCH_VERIFICATION_PROMPT


def test_a_fresh_ready_outline_must_name_its_focus():
    from clipflow.application.editing.validation import validate_sequence_outline
    raw = json.dumps(payload(["a","b","c"]))
    from clipflow.application.editing.validation import MissingFocus
    with pytest.raises(MissingFocus, match="must name its focus"):
        validate_sequence_outline(raw,{"a","b","c"},40,2,require_focus=True)
    validate_sequence_outline(raw,{"a","b","c"},40,2)
    empty = json.dumps(dict(status="insufficient_context",summary="Not enough evidence",chapters=[]))
    validate_sequence_outline(empty,set(),40,2,require_focus=True)


def test_the_outline_sees_one_card_per_scene(library, monkeypatch):
    from clipflow.application.editing import planning
    from clipflow.contracts.media import SceneCard
    monkeypatch.setattr(planning, "outline_scene_cards",
                        lambda snapshot, ids, video: [SceneCard(i, b"jpg", "image/jpeg") for i in range(len(ids))])
    seen=[]
    class Provider:
        name,model="fake","cards"
        def generate(self,request,repair_hint=None):
            seen.append(request)
            return json.dumps(dict(payload([s["shot_id"] for s in request.storyboard["scenes"]]),focus=FOCUS))
    planning.outline_source(library[0],library[1],theme="Cards",output_path=library[2].with_name("cards.json"),
                            duration=4,chapter_count=2,provider=Provider())
    scenes=seen[0].storyboard["scenes"]
    assert [c.candidate_index for c in seen[0].scene_cards]==[s["scene_id"] for s in scenes]==list(range(len(scenes)))


def test_scene_cards_come_from_the_video_and_an_unreadable_one_gives_none(tmp_path):
    import cv2, numpy as np
    from clipflow.application.editing.planning import outline_scene_cards
    video=tmp_path/"v.mp4"
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),12,(128,96))
    for i in range(48):
        writer.write(np.full((96,128,3),i*5,np.uint8))
    writer.release()
    snapshot=dict(shots=[dict(shot_id=sid,candidate=dict(asset_id="v",file_path="moved.mp4",source_start=a,source_end=a+1.5))
                         for sid,a in (("x",0.0),("y",2.0))])
    cards=outline_scene_cards(snapshot,["y","x"],video)
    assert [c.candidate_index for c in cards]==[0,1] and all(c.image_bytes for c in cards)
    assert outline_scene_cards(snapshot,["x"],tmp_path/"missing.mp4")==[]


def test_outline_prompts_ask_to_choose_by_the_cards():
    from clipflow.application.editing.dialogue_timing import VOICE_OUTLINE_PROMPT
    from clipflow.application.editing.prompts import OUTLINE_PROMPT
    assert "trust the cards over them" in OUTLINE_PROMPT and "trust the cards over them" in VOICE_OUTLINE_PROMPT
