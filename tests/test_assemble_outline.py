"""Whole-outline assembly validates confirmed evidence before selecting a proposal."""

import json

import pytest
from tests.catalog_fixtures import library
from tests.test_outline_retrieval import Provider as Verifier
from tests.test_outline_retrieval import outline
from tests.test_semantic_catalog_search import Encoder

from clipflow.interfaces.commands import providers as command_providers


@pytest.fixture
def candidates(library,monkeypatch):
    from clipflow.application.editing import planning as module
    from clipflow.application.editing.retrieval import retrieve_outline
    path=outline(library)
    p=json.loads(path.read_text())
    p["target_duration"]=4.5
    for c in p["chapters"]: c["needs"]=c["needs"][:1]
    path.write_text(json.dumps(p))
    retrieved=library[2].with_name("candidates.json")
    retrieve_outline(path,library[1],output_path=retrieved,provider=Verifier(),encoder=Encoder(),max_model_dispatches=1)
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,shots,**k:
        {str(i):[(s.source_start,s.source_end)] for i,s in enumerate(shots)})
    return retrieved


def test_preparation_needs_no_provider_and_preserves_all_chapters(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    result=assemble_outline(candidates,library[1],output_path=library[2])
    r=json.loads(library[2].read_text())
    assert result["status"]=="assembly_prepared" and result["model_dispatches"]==0
    assert len(r["chapters"])==3 and len(r["parts"])==3
    assert r["proposals"] and not r.get("shots")
    assert sum(r["proposals"][0]["chapter_durations"])==pytest.approx(4.5)


def test_optional_editorial_selection_is_cached_and_explains_each_position(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    class Provider:
        name,model="fake","assembly"
        calls=0
        def generate(self,request):
            self.calls+=1
            assert not request.scene_cards
            return json.dumps(dict(status="ready",proposal_index=0,summary="Coherent progression",reasons=[
                dict(part_index=i,purpose="Show the supported need",transition_reason="Continue the portrait")
                for i in range(3)]))
    p=Provider()
    for i in range(2):
        output=library[2].with_name(f"assembly-{i}.json")
        r=assemble_outline(candidates,library[1],output_path=output,provider=p,max_model_dispatches=1 if i==0 else 0)
        saved=json.loads(output.read_text())
        assert r["status"]=="assembled_untimed" and r["model_dispatches"]==(1 if i==0 else 0)
        assert len(saved["shots"])==3 and len({s["shot_id"] for s in saved["shots"]})==3
    assert p.calls==1


def test_safe_capacity_shortage_does_not_call_a_model(library,candidates,monkeypatch):
    from clipflow.application.editing import planning as module
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,shots,**k:
        {str(i):[(s.source_start,s.source_start+.3)] for i,s in enumerate(shots)})
    class Forbidden:
        def generate(self,request): raise AssertionError("Cannot select an infeasible proposal")
    r=module.assemble_outline(candidates,library[1],output_path=library[2],provider=Forbidden(),max_model_dispatches=1)
    assert r["status"]=="insufficient_capacity" and r["model_dispatches"]==0


def test_unconfirmed_or_tampered_position_is_rejected(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    r=json.loads(candidates.read_text())
    r["parts"][0]["verified_shot_ids"].append("invented")
    candidates.write_text(json.dumps(r))
    with pytest.raises(ValueError,match="confirmed"):
        assemble_outline(candidates,library[1],output_path=library[2])


def test_zero_budget_keeps_proposals_without_selecting_one(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    class Forbidden:
        name,model="fake","no-selection"
        def generate(self,request): raise AssertionError("Zero budget forbids dispatch")
    r=assemble_outline(candidates,library[1],output_path=library[2],provider=Forbidden())
    assert r["status"]=="selection_pending" and r["model_dispatches"]==0
    assert not json.loads(library[2].read_text()).get("shots")


@pytest.mark.parametrize("choice",[99,0])
def test_invalid_editorial_choice_is_not_published_but_raw_is_cached(library,candidates,choice):
    from clipflow.application.editing.planning import assemble_outline
    class Broken:
        name,model="fake","invalid-selection"
        def generate(self,request):
            return json.dumps(dict(status="ready",proposal_index=choice,summary="Bad selection",reasons=[]))
    with pytest.raises(ValueError,match="every position"):
        assemble_outline(candidates,library[1],output_path=library[2],provider=Broken(),max_model_dispatches=1)
    assert not library[2].exists()
    assert list((library[1].parent/"chapter-assembly").glob("*.json"))


def test_prepared_assembly_is_not_accepted_as_a_timed_sequence(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    from clipflow.application.editing.timing import time_sequence
    assemble_outline(candidates,library[1],output_path=library[2])
    with pytest.raises(ValueError,match="ready retrieved"):
        time_sequence(library[2],"unused.mp3",library[2].with_suffix(".mp4"),catalog_path=library[1])




def test_disconnected_safe_ranges_are_not_added_as_one_hold(library,candidates,monkeypatch):
    from clipflow.application.editing import planning as module
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,shots,**k:{str(i):[
        (s.source_start,s.source_start+.9),(s.source_start+1.1,s.source_end)] for i,s in enumerate(shots)})
    r=module.assemble_outline(candidates,library[1],output_path=library[2])
    assert r["status"]=="insufficient_capacity"


def test_editorial_model_can_decline_all_feasible_assignments(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    class Decline:
        name,model="fake","decline"
        def generate(self,request):
            return json.dumps(dict(status="insufficient_context",proposal_index=None,
                                  summary="No coherent transitions are supported.",reasons=[]))
    r=assemble_outline(candidates,library[1],output_path=library[2],provider=Decline(),max_model_dispatches=1)
    assert r["status"]=="needs_revision" and r["selected"]==0
    assert not json.loads(library[2].read_text()).get("shots")


def window(start, end, beats):
    from clipflow.contracts.music import BeatPoint, MusicAnalysis
    return MusicAnalysis(file_path="song.mp3", duration=30, bpm=120, best_start=start, best_end=end,
                         beats=[BeatPoint(time=t) for t in beats])


def test_fixed_window_offers_only_assignments_that_time_on_its_events(library, candidates):
    from clipflow.application.editing.planning import assemble_outline
    dense = window(10, 14.5, [round(10 + i * .1, 1) for i in range(46)])
    r = assemble_outline(candidates, library[1], output_path=library[2], music_window=dense)
    assert r["status"] == "assembly_prepared" and r["proposals"] >= 1

    class Forbidden:
        name, model = "fake", "no-untimed-selection"

        def generate(self, request):
            raise AssertionError("An assignment that cannot be timed must not reach the model")

    # Only the window edges are music events, so three shots have nowhere to cut.
    sparse = window(10, 14.5, [10, 14.5])
    output = library[2].with_name("sparse.json")
    r = assemble_outline(candidates, library[1], output_path=output, provider=Forbidden(), max_model_dispatches=1,
                         music_window=sparse)
    assert r["status"] == "timing_infeasible" and r["model_dispatches"] == 0
    saved = json.loads(output.read_text())
    # The timed search offers no untimeable set, so nothing is filtered afterwards.
    assert saved["proposals"] == [] and "untimed_proposals" not in saved
