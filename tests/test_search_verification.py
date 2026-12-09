"""Visual search checks reject missing actions and preserve evidence boundaries."""

import json

import pytest
from tests.test_catalog_search import caption, library

from clipflow.contracts.media import SceneCard
from clipflow.interfaces.commands import providers as command_providers


def pair(query=0, scene=0, verdict="confirmed"):
    return dict(query_index=query, scene_id=scene, seen="Sampled frames", verdict=verdict,
                reason="The requested object and action are visible.")


def test_exact_pair_coverage_and_uncertainty():
    from clipflow.scenes import parse_search_verification, prepare_search_verification
    scenes = [dict(shot_id="a", sample_times=[1.1], source_range=[1,2])]
    request = prepare_search_verification(["A man playing guitar", "A man"], scenes,
                                        [SceneCard(0,b"jpeg","image/jpeg")], [(0,0),(1,0)])
    parsed = parse_search_verification(json.dumps({"decisions": [
        pair(verdict="rejected"), pair(1,verdict="uncertain")]}), [(0,0),(1,0)])
    assert [d.verdict for d in parsed] == ["rejected","uncertain"]
    assert len(request.scene_cards) == 1
    assert request.storyboard["queries"] == ["A man playing guitar", "A man"]
    for decisions in ([pair()], [pair(),pair()], [pair(),pair(3)],
                      [dict(pair(),verdict="probably")]):
        with pytest.raises(ValueError):
            parse_search_verification(json.dumps({"decisions":decisions}), [(0,0),(1,0)])


def test_verification_cache_reuses_response_and_preserves_invalid_raw(tmp_path):
    from clipflow.application.editing.retrieval import verify_search_pool
    from clipflow.catalog.cache import save_evidence_image
    evidence = dict(save_evidence_image(tmp_path,b"jpeg"),sample_times=[.1],
                    source_range=[0,1],mime_type="image/jpeg")
    hit = dict(shot_id="a",description_key=["a","recipe","evidence"],evidence=evidence)
    groups = [dict(query="A man playing guitar",hits=[hit])]

    class Provider:
        name,model,calls = "fake","vision",0
        def generate(self,request):
            self.calls += 1
            return json.dumps({"decisions":[pair(verdict="rejected")]})

    provider = Provider()
    first = verify_search_pool(tmp_path,groups,{"a":hit},provider)
    assert first["model_dispatches"] == 1
    assert first["decisions"][0]["verdict"] == "rejected"
    assert verify_search_pool(tmp_path,groups,{"a":hit},provider)["cache_hit"]
    assert provider.calls == 1
    groups[0]["query"] = "A man driving"
    verify_search_pool(tmp_path,groups,{"a":hit},provider)
    assert provider.calls == 2
    assert verify_search_pool(tmp_path,groups,{},provider)["model_dispatches"] == 0

    class Broken(Provider):
        model = "broken"
        def generate(self,request,repair_hint=None):
            self.calls += 1
            return '{"decisions":[]}'

    broken = Broken()
    # An empty answer is asked once more; still empty, its pairs stay unchecked instead of failing.
    assert verify_search_pool(tmp_path,groups,{"a":hit},broken)["decisions"] == []
    assert broken.calls == 2
    assert any(json.loads(p.read_text())["response"] == '{"decisions":[]}'
               for p in (tmp_path/"search-verifications").glob("*.json"))


class ReviewProvider:
    name,model = "fake","vision"

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = 0

    def generate(self,request):
        self.calls += 1
        return json.dumps({"decisions":[dict(p, seen="Sampled frames", verdict=self.verdict,
            reason="Visible sampled evidence was checked.") for p in request.storyboard["pairs"]]})


@pytest.mark.parametrize("verdict,status",[("rejected","no_confirmed_candidate"),
    ("uncertain","incomplete_evidence"),("confirmed","confirmed_candidates")])
def test_application_filters_but_retains_audit_and_reuses_cache(library,tmp_path,verdict,status):
    from clipflow.application.sources.search import search_source
    provider = ReviewProvider(verdict)
    for iteration in range(2):
        output = tmp_path/f"checked-{iteration}.json"
        result = search_source(library[3],library[4],["goggles"],output_path=output,
                               verification_provider=provider)
        report = json.loads(output.read_text())
        assert len(report["results"]) == (1 if verdict == "confirmed" else 0)
        assert len(report["retrieval_results"]) == 1
        assert report["queries"][0]["verification_status"] == status
        assert result["model_dispatches"] == (1 if iteration == 0 else 0)
        assert verdict in result["review"].read_text()
    assert provider.calls == 1


def test_budgeted_and_empty_queries_do_not_become_confirmed(library,tmp_path):
    from clipflow.application.sources.search import search_source
    library[2](2,caption(action="Goggles close-up"))
    output=tmp_path/"budget.json"
    provider=ReviewProvider("rejected")
    search_source(library[3],library[4],["goggles","spaceship"],output_path=output,
                  max_results=1,verification_provider=provider)
    report=json.loads(output.read_text())
    assert report["queries"][0]["verification_status"] == "incomplete_evidence"
    assert report["queries"][1]["verified_hits"] == []
    assert report["results"] == []
    assert any(h["visual_verification"]["verdict"] == "not_checked" for h in report["queries"][0]["hits"])


def test_cli_explicit_verification_constructs_provider(library,tmp_path,monkeypatch,capsys):
    from clipflow.interfaces import cli
    provider = ReviewProvider("rejected")
    monkeypatch.setattr(command_providers, "create_director_provider",lambda *a,**k:provider)
    assert cli.main(["search-source","--video",str(library[3]),"--catalog",str(library[4]),
        "--query","goggles","--verify-visual","--output",str(tmp_path/"cli.json")]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == 0
    assert provider.calls == 1


def test_corrupt_assets_prevent_dispatch(library,tmp_path):
    from clipflow.application.sources.search import search_source
    provider = ReviewProvider("confirmed")
    evidence=library[0].get_description(library[5])["evidence"]
    (tmp_path/evidence["image"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="evidence"):
        search_source(library[3],library[4],["goggles"],output_path=tmp_path/"bad.json",
                      verification_provider=provider)
    assert provider.calls == 0
    assert not (tmp_path/"bad.json").exists()


def test_a_shared_shot_is_confirmed_only_for_the_matching_query(library,tmp_path):
    from clipflow.application.sources.search import search_source

    class Mixed(ReviewProvider):
        def generate(self,request):
            return json.dumps({"decisions":[dict(p, seen="Sampled frames", verdict="rejected" if p["query_index"]==0
                else "confirmed",reason="Only the second need matches.") for p in request.storyboard["pairs"]]})

    output=tmp_path/"shared.json"
    search_source(library[3],library[4],["man","goggles"],output_path=output,
                  verification_provider=Mixed("unused"))
    report=json.loads(output.read_text())
    assert len(report["results"]) == 1
    assert report["results"][0]["matched_queries"] == ["goggles"]
    assert "visual_verification" not in report["results"][0]
    assert "visual_verification" not in report["retrieval_results"][0]
    assert report["queries"][0]["verified_hits"] == []


def test_provider_failure_does_not_publish_unverified_results(library,tmp_path):
    from clipflow.application.sources.search import search_source

    class Failed(ReviewProvider):
        def generate(self,request):
            raise RuntimeError("Service unavailable")

    with pytest.raises(RuntimeError,match="unavailable"):
        search_source(library[3],library[4],["goggles"],output_path=tmp_path/"failed.json",
                      verification_provider=Failed("unused"))
    assert not (tmp_path/"failed.json").exists()
    assert not (tmp_path/"failed.html").exists()


def test_verification_html_escapes_model_reasons(library,tmp_path):
    from clipflow.application.sources.search import search_source

    class UnsafeReason(ReviewProvider):
        def generate(self,request):
            return json.dumps({"decisions":[dict(p, seen="Sampled frames", verdict="rejected",reason="<script>unsafe</script>")
                                          for p in request.storyboard["pairs"]]})

    r=search_source(library[3],library[4],["goggles"],output_path=tmp_path/"escaped.json",
                    verification_provider=UnsafeReason("unused"))
    html=r["review"].read_text()
    assert "<script>unsafe</script>" not in html
    assert "&lt;script&gt;unsafe&lt;/script&gt;" in html


def test_one_reason_for_many_scenes_is_sent_back_at_submit():
    from clipflow.application.editing.retrieval import generic_verification_answer

    # Live 56da87ff: one stock reason covered most candidates; scene 13 repeats for two queries.
    lazy = [dict(query_index=q, scene_id=s, seen=f"Frames of scene {s}", verdict="uncertain",
                 reason="Cannot confirm all requested details.") for q, s in [(0, 13), (0, 10), (1, 8), (1, 13)]]
    with pytest.raises(ValueError, match=r"the same reason .* scenes \[8, 10, 13\]"):
        generic_verification_answer(json.dumps({"decisions": lazy}))
    honest = [dict(d, reason=f"Scene {d['scene_id']} shows only water.") for d in lazy]
    generic_verification_answer(json.dumps({"decisions": honest}))
    same_scene = [dict(d, reason="Only water and a stone edge.") for d in lazy if d["scene_id"] == 13]
    generic_verification_answer(json.dumps({"decisions": same_scene}))


def test_where_the_subject_is_seen_reaches_the_part_candidates():
    from clipflow.application.editing.retrieval import _record_part_candidates
    from clipflow.scenes.models import SearchDecision

    old = SearchDecision(query_index=0, scene_id=0, seen="A man", verdict="confirmed", reason="Shown")
    assert old.visible == "throughout"  # answers cached before the field keep today's trims
    hits = [dict(shot_id=s, source_start=0, source_end=3) for s in ("a", "b")]
    decisions = {(0, "a"): dict(verdict="confirmed", seen="A man", reason="Shown", visible="end"),
                 (0, "b"): dict(verdict="confirmed", seen="A man", reason="Shown")}
    part = {}
    _record_part_candidates(part, dict(hits=hits), decisions, {}, 0, 0)
    assert [c.get("visible") for c in part["candidates"]] == ["end", None]
