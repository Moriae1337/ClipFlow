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
        return json.dumps(dict(decisions=[dict(p, seen="Sampled frames", verdict="confirmed",reason="Visible evidence matches.")
                                         for p in request.storyboard["pairs"]]))


def run(library,path,provider=None,**kwargs):
    from clipflow.application.editing.retrieval import retrieve_outline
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
    from clipflow.application.editing.retrieval import retrieve_outline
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
            return json.dumps(dict(decisions=[dict(p, seen="Sampled frames", verdict="uncertain",reason="Action is occluded.")
                                             for p in request.storyboard["pairs"]]))
    result=run(library,outline(library),Uncertain(),max_model_dispatches=2)
    report=json.loads(library[2].read_text())
    assert result["status"]=="needs_more_evidence"
    # Shots the outline chose stay; the rest keep the check's uncertainty.
    assert all(c["verdict"]=="uncertain" for p in report["parts"] for c in p["candidates"]
               if c["shot_id"] not in p["supporting_shot_ids"])


def test_an_empty_later_answer_is_asked_again_within_the_budget(library):
    class Broken(Provider):
        def generate(self, request, repair_hint=None):
            if self.requests:
                self.requests.append((request, repair_hint))
                return '{"decisions":[]}'
            return super().generate(request)
    provider = Broken()
    result = run(library, outline(library), provider, max_model_dispatches=3)
    report = json.loads(library[2].read_text())
    # The repair is the third request and names what was missing; its empty answer leaves the need unchecked.
    assert len(provider.requests) == 3 and "Missing" in provider.requests[2][1]
    assert result["status"] == "verification_pending" and report["parts"][8]["status"] == "unchecked"


def test_a_repeated_or_missing_pair_keeps_the_rest_without_a_new_request(library):
    class Sloppy(Provider):
        def generate(self, request, repair_hint=None):
            assert repair_hint is None  # one of eight or more pairs missing needs no new request
            self.requests.append(request)
            pairs = request.storyboard["pairs"]
            if len(pairs) < 8:
                return super().generate(request)
            decisions = [dict(p, seen="Sampled frames", verdict="confirmed", reason="Visible.") for p in pairs[1:]]
            decisions.append(dict(pairs[1], seen="Sampled frames", verdict="rejected", reason="Second look."))
            return json.dumps(dict(decisions=decisions))
    provider = Sloppy()
    run(library, outline(library), provider, max_model_dispatches=4)
    report = json.loads(library[2].read_text())
    first = report["batches"][0]
    assert "Missing" in first["answer_problem"] and "Repeated" in first["answer_problem"]
    verdicts = {(p["part_index"], c["shot_id"]): c["verdict"] for p in report["parts"] for c in p["candidates"]}
    assert "uncertain" in verdicts.values() and "confirmed" in verdicts.values()


def test_an_unreadable_answer_is_repaired_once(library):
    class Garbled(Provider):
        def generate(self, request, repair_hint=None):
            if not self.requests:
                self.requests.append(request)
                return "not json"
            if len(self.requests) == 1:
                assert "not valid JSON" in repair_hint
            return super().generate(request)
    provider = Garbled()
    result = run(library, outline(library), provider, max_model_dispatches=4)
    assert result["status"] != "verification_pending"
    assert json.loads(library[2].read_text())["parts"][0]["verified_shot_ids"]


def _decisions(report):
    return {(p["visual_query"], c["shot_id"]): dict(verdict=c["verdict"], reason=c["reason"])
            for p in report["parts"] for c in p["candidates"] if c["verdict"] != "not_checked"}


def _rerun(library, path, provider, known, name):
    from clipflow.application.editing.retrieval import retrieve_outline
    output = library[2].with_name(name)
    result = retrieve_outline(path, library[1], output_path=output, provider=provider, encoder=Encoder(),
                              max_model_dispatches=2, known_decisions=known)
    return result, json.loads(output.read_text())


def test_known_pairs_are_reused_without_a_model_request(library):
    path = outline(library)
    run(library, path, Provider(), max_model_dispatches=2)
    known = {k: dict(v, reason="Earlier check.") for k, v in _decisions(json.loads(library[2].read_text())).items()}
    provider = Provider()
    result, report = _rerun(library, path, provider, known, "reused.json")
    assert provider.requests == [] and result["model_dispatches"] == 0
    assert all(c["reason"] == "Earlier check." for p in report["parts"] for c in p["candidates"])
    # Reused confirmations keep their evidence in the pool, so assembly can still check them.
    pool = {h["shot_id"] for h in report["retrieval_pool"]}
    assert all(set(p["verified_shot_ids"]) <= pool for p in report["parts"])


def test_only_unknown_pairs_reach_the_model(library):
    path = outline(library)
    run(library, path, Provider(), max_model_dispatches=2)
    known = {k: v for k, v in _decisions(json.loads(library[2].read_text())).items() if k[0] == "Man hand 0"}
    provider = Provider()
    _, report = _rerun(library, path, provider, known, "partial.json")
    sent = [p["query_index"] for r in provider.requests[:1] for p in r.storyboard["pairs"]]
    assert sent and 0 not in sent  # query 0 of the first batch is "Man hand 0"
    assert report["parts"][0]["verified_shot_ids"]


def test_twelve_needs_share_one_verification_sheet(library):
    # Live b1b51267: 140 of 144 used shots were first hits, so 12 needs share one 20-image sheet.
    provider = Provider()
    run(library, outline(library), provider, max_model_dispatches=2, batch_size=12)
    report = json.loads(library[2].read_text())
    assert [len(b["part_indices"]) for b in report["batches"]] == [9]
    assert len(provider.requests) == 1


def test_hits_per_need_is_bounded(library):
    with pytest.raises(ValueError, match="hits per need"):
        run(library, outline(library), hits_per_need=13)


def test_top_up_checks_hits_the_image_cap_left_out_only_for_empty_needs(library, monkeypatch):
    from clipflow.application.editing import retrieval
    monkeypatch.setattr(retrieval, "POOL_LIMIT", 1)

    class RejectFirst(Provider):
        def generate(self, request):
            if self.requests:
                return super().generate(request)
            self.requests.append(request)
            return json.dumps(dict(decisions=[dict(p, seen="Sampled frames", verdict="rejected", reason="No hand.")
                                              for p in request.storyboard["pairs"]]))
    provider = RejectFirst()
    run(library, outline(library), provider, max_model_dispatches=5)
    report = json.loads(library[2].read_text())
    top_ups = [b for b in report["batches"] if b.get("top_up")]
    assert top_ups and all(p["verified_shot_ids"] for p in report["parts"])
    rejected = report["batches"][0]["image_shot_ids"][0]
    # The rejected pairs are reused, not sent again, and do not take the single image slot.
    assert all(rejected not in b["image_shot_ids"] for b in top_ups)
    assert all(c["verdict"] == "rejected" for p in report["parts"][:8] for c in p["candidates"]
               if c["shot_id"] == rejected and rejected not in p["supporting_shot_ids"])


def test_the_outline_chosen_shot_leads_and_survives_a_rejecting_check(library, monkeypatch):
    from clipflow.application.editing import retrieval

    class Reject(Provider):
        def generate(self, request):
            self.requests.append(request)
            return json.dumps(dict(decisions=[dict(p, seen="Sampled frames", verdict="rejected",
                                                   reason="Not the full requested action.")
                                              for p in request.storyboard["pairs"]]))
    path = outline(library)
    chosen = library[3]["shots"][0]["shot_id"]  # needs 0, 3 and 6 cite it
    real = retrieval.hybrid_search

    def text_search_misses_it(*args, **kwargs):
        hits = real(*args, **kwargs)
        # Live cf04: text search missed shots the outline chose, so they never reached the candidates.
        return hits if kwargs["min_similarity"] < 0 else [h for h in hits if h["shot_id"] != chosen]
    monkeypatch.setattr(retrieval, "hybrid_search", text_search_misses_it)
    run(library, path, Reject(), max_model_dispatches=2)
    report = json.loads(library[2].read_text())
    first = report["parts"][0]["candidates"]
    assert first[0]["shot_id"] == chosen and first[0]["verdict"] == "confirmed"
    assert first[0]["reason"].startswith("Chosen by the outline from its image card. Check: Not the full")
    assert report["parts"][0]["verified_shot_ids"] == [chosen]
    assert all(c["verdict"] == "rejected" for c in first[1:])



def test_top_up_without_budget_keeps_earlier_verdicts(library, monkeypatch):
    from clipflow.application.editing import retrieval
    monkeypatch.setattr(retrieval, "POOL_LIMIT", 1)
    result = run(library, outline(library), Provider(), max_model_dispatches=1)
    report = json.loads(library[2].read_text())
    assert result["status"] == "verification_pending"
    assert not any(b.get("top_up") for b in report["batches"])
    assert report["parts"][0]["verified_shot_ids"]


def test_trusted_citations_confirm_only_a_needs_own_pooled_shots(tmp_path):
    from clipflow.application.editing.retrieval import trust_outline_citations

    def candidate(sid):
        return dict(shot_id=sid, verdict="not_checked", reason="Verification not performed.")

    report = tmp_path / "retrieved.json"
    report.write_text(json.dumps(dict(
        retrieval_pool=[dict(shot_id="a"), dict(shot_id="b")],
        parts=[
            dict(part_index=0, supporting_shot_ids=["a"], candidates=[candidate("a"), candidate("b")]),
            dict(part_index=1, supporting_shot_ids=["c"], candidates=[candidate("c"), candidate("b")]),
        ],
    )))
    trusted = trust_outline_citations(report)
    assert [p["verified_shot_ids"] for p in trusted["parts"]] == [["a"], []]
    assert trusted["parts"][0]["candidates"][1]["verdict"] == "not_checked"
    assert trusted["distinct_assignment_possible"] is False and trusted["status"] == "needs_revision"
    assert len(trusted["retrieval_sha256"]) == 64


def test_fast_retrieval_ranks_a_cited_shots_free_source_neighbours_right_after_it(library):
    # Live 000d ch0: widened search hits came from anywhere and 6 cuts jumped back in time.
    shots=sorted(library[3]["shots"],key=lambda s:s["candidate"]["source_start"])
    ids=[s["shot_id"] for s in shots]
    needs=[dict(purpose="Need 0",visual_query="Man hand",supporting_shot_ids=[ids[1]]),
           dict(purpose="Need 1",visual_query="Man hand",supporting_shot_ids=[ids[0]])]
    path=library[2].with_name("outline.json")
    path.write_text(json.dumps(dict(source_id=library[3]["source_id"],analysis_id=library[3]["analysis_id"],
        status="ready",summary="One chapter",theme="Portrait",target_duration=4,
        chapters=[dict(purpose="Chapter",duration_budget_seconds=4,needs=needs)])))
    run(library,path,neighbours=True)
    parts=json.loads(library[2].read_text())["parts"]
    # Need 0's other neighbour is cited by need 1, so only the free one follows its own shot.
    assert [c["shot_id"] for c in parts[0]["candidates"][:2]]==[ids[1],ids[2]]
    assert parts[1]["candidates"][0]["shot_id"]==ids[0]
