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
            assert not request.scene_cards
            return json.dumps(payload([s["shot_id"] for s in request.storyboard["scenes"]]))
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
            return json.dumps(payload(self.answers.pop(0)))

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
