"""Batched outline retrieval preserves global context and explicit dispatch budgets."""

import json

import pytest
from tests.catalog_fixtures import library
from tests.test_semantic_catalog_search import Encoder

from clipflow.interfaces.commands import providers as command_providers


def outline(library):
    ids=[s["shot_id"] for s in library[3]["shots"]]
    needs=[dict(purpose=f"Need {i}",visual_query=f"Man hand {i}",supporting_shot_ids=[ids[i%3]]) for i in range(9)]
    report=dict(source_id=library[3]["source_id"],analysis_id=library[3]["analysis_id"],
        status="ready",summary="Three visual chapters",theme="Portrait",target_duration=40,chapters=[
        dict(purpose=f"Chapter {i}",duration_budget_seconds=10,needs=needs[i*3:i*3+3]) for i in range(3)])
    path=library[2].with_name("outline.json")
    path.write_text(json.dumps(report))
    return path


class Provider:
    name,model="fake","batches"
    def __init__(self): self.requests=[]
    def generate(self,request):
        self.requests.append(request)
        return json.dumps(dict(decisions=[dict(p,verdict="confirmed",reason="Visible evidence matches.")
                                         for p in request.storyboard["pairs"]]))


def run(library,path,provider=None,**kwargs):
    from clipflow.application.catalog.retrieval.service import retrieve_outline
    return retrieve_outline(path,library[1],output_path=library[2],provider=provider,encoder=Encoder(),**kwargs)


def test_nine_needs_keep_chapter_identity_and_cross_batch_shared_candidates(library):
    path=outline(library)
    provider=Provider()
    result=run(library,path,provider,max_model_dispatches=2)
    report=json.loads(library[2].read_text())
    assert [len(b["part_indices"]) for b in report["batches"]]==[8,1]
    assert [p["part_index"] for p in report["parts"]]==list(range(9))
    assert [p["chapter_index"] for p in report["parts"]]==[0,0,0,1,1,1,2,2,2]
    assert len(provider.requests)==2 and result["model_dispatches"]==2
    assert all(len(r.scene_cards)<=20 for r in provider.requests)
    assert report["parts"][8]["verified_shot_ids"]
    assert report["shared_candidates"]
    assert not report["distinct_assignment_possible"]  # Three shots cannot fill nine needs.
    assert result["status"]=="needs_revision"


def test_budget_exhaustion_is_unchecked_not_rejected_and_cached_resume_is_free(library):
    from clipflow.application.catalog.retrieval.service import retrieve_outline
    path=outline(library)
    provider=Provider()
    result=run(library,path,provider,max_model_dispatches=1)
    report=json.loads(library[2].read_text())
    assert result["status"]=="verification_pending" and len(provider.requests)==1
    assert report["parts"][8]["status"]=="unchecked"
    assert all(d["verdict"]=="not_checked" for d in report["parts"][8]["candidates"])
    output=library[2].with_name("resume.json")
    result=retrieve_outline(path,library[1],output_path=output,provider=provider,encoder=Encoder(),max_model_dispatches=1)
    assert result["model_dispatches"]==1 and len(provider.requests)==2
    result=retrieve_outline(path,library[1],output_path=library[2].with_name("cached.json"),
        provider=provider,encoder=Encoder(),max_model_dispatches=0)
    assert result["model_dispatches"]==0 and len(provider.requests)==2


def test_local_retrieval_never_constructs_a_verifier_or_claims_confirmation(library):
    result=run(library,outline(library))
    report=json.loads(library[2].read_text())
    assert result["model_dispatches"]==0 and result["status"]=="retrieved_unverified"
    assert not any(p["verified_shot_ids"] for p in report["parts"])


def test_prepared_context_and_changed_source_cannot_be_retrieved(library):
    path=outline(library)
    library[0].write_bytes(b"changed")
    provider=Provider()
    with pytest.raises(ValueError,match="changed"):
        run(library,path,provider,max_model_dispatches=2)
    assert not provider.requests
    path.write_text(json.dumps(dict(status="prepared")))
    with pytest.raises(ValueError,match="ready"):
        run(library,path)


def test_uncertainty_is_not_a_negative_decision(library):
    class Uncertain(Provider):
        def generate(self,request):
            return json.dumps(dict(decisions=[dict(p,verdict="uncertain",reason="Action is occluded.")
                                             for p in request.storyboard["pairs"]]))
    result=run(library,outline(library),Uncertain(),max_model_dispatches=2)
    report=json.loads(library[2].read_text())
    assert result["status"]=="needs_more_evidence"
    assert all(p["status"]=="uncertain" for p in report["parts"])


def test_invalid_later_response_preserves_earlier_cache_for_resume(library):
    class Broken(Provider):
        def generate(self,request):
            if self.requests:
                self.requests.append(request)
                return '{"decisions":[]}'
            return super().generate(request)
    provider=Broken()
    path=outline(library)
    with pytest.raises(ValueError,match="exactly"):
        run(library,path,provider,max_model_dispatches=2)
    assert not library[2].exists() and len(provider.requests)==2
    with pytest.raises(ValueError,match="exactly"):
        run(library,path,provider,max_model_dispatches=0)
    assert len(provider.requests)==2


