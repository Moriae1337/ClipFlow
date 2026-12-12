"""Application retrieval closes storage before cached, budgeted inference."""

import json
import sqlite3
from contextlib import closing

import pytest
from tests.integration.dialogue.test_dialogue_context import transcript as transcript
from tests.unit.dialogue.test_dialogue_retrieval_validation import candidate

from clipflow.dialogue.store import save_transcript
from clipflow.infrastructure.migrations import migrate


class Provider:
    name, model = "fixture", "retrieval-test"

    def __init__(self):
        self.requests = []

    def generate(self, request, repair_hint=None):
        self.requests.append(request)
        window = request.storyboard["evidence"]["windows"][0]
        return json.dumps(
            dict(
                status="ready",
                moments=[candidate(window["transcript_id"], (window["match_segment_indexes"][0],))],
            )
        )


@pytest.fixture
def library(tmp_path, transcript):
    path = tmp_path / "catalog.sqlite3"
    transcript.segments[5].text = "Threat now."
    with closing(sqlite3.connect(path)) as connection:
        migrate(connection)
        tid = save_transcript(connection, "source", transcript)
    return path, tid


def select(library, tmp_path, provider, **changes):
    from clipflow.application.dialogue_retrieval import select_retrieved_dialogue

    path, tid = library
    args = dict(
        catalog_path=path,
        transcript_ids=[tid],
        keywords="threat",
        brief="Find a threat.",
        target_duration_seconds=20,
        voice_budget_seconds=5,
        provider=provider,
        cache_root=tmp_path / "cache",
    )
    args.update(changes)
    return select_retrieved_dialogue(**args)


def test_application_returns_original_excerpt_and_reuses_exact_cache(library, tmp_path):
    provider = Provider()
    result = select(library, tmp_path, provider)
    assert result["status"] == "candidates_ready"
    assert result["excerpts"][0][1].text == "Threat now."
    assert not result["inference"]["cache_hit"]
    again = select(library, tmp_path, provider)
    assert again["excerpts"] == result["excerpts"]
    assert again["inference"]["cache_hit"] and len(provider.requests) == 1


def test_changed_brief_or_budget_causes_fresh_dispatch(library, tmp_path):
    provider = Provider()
    select(library, tmp_path, provider)
    select(library, tmp_path, provider, brief="Find a different threat.")
    select(library, tmp_path, provider, voice_budget_seconds=3)
    assert len(provider.requests) == 3


class RepairingProvider(Provider):
    def __init__(self, queries):
        super().__init__()
        self.queries = queries

    def generate(self, request, repair_hint=None):
        if request.response_schema.__name__ == "DialogueQueryPlan":
            self.requests.append(request)
            return json.dumps(
                dict(
                    status="ready" if self.queries else "needs_brief",
                    queries=self.queries,
                    explanation="Use original transcript vocabulary.",
                )
            )
        return super().generate(request, repair_hint)


def test_no_hits_retries_once_and_reports_both_queries(library, tmp_path):
    provider = RepairingProvider(["stillmissing"])
    result = select(library, tmp_path, provider, keywords="spaceship")
    assert result["status"] == "no_hits"
    assert result["original_queries"] == ["spaceship"]
    assert result["queries"] == ["stillmissing"]
    assert len(provider.requests) == 1
    assert result["query_repair"]["status"] == "ready"


def test_japanese_query_repair_uses_original_text_and_reuses_cache(library, tmp_path):
    from clipflow.dialogue.store import get_transcript

    path, tid = library
    with closing(sqlite3.connect(path)) as connection:
        original = get_transcript(connection, tid)
        original.language = "ja"
        original.segments[5].text = "死神クイズに回答者はいらない"
        revised = save_transcript(connection, "source", original)
    provider = RepairingProvider([original.segments[5].text])
    result = select((path, revised), tmp_path, provider, keywords="gum and rubber")
    assert result["status"] == "candidates_ready"
    assert result["excerpts"][0][1].text == original.segments[5].text
    evidence = provider.requests[0].storyboard
    assert evidence["failed_queries"] == ["gum and rubber"]
    assert evidence["sources"][0]["language"] == "ja"
    assert original.segments[5].text in evidence["sources"][0]["segments"]
    assert len(provider.requests) == 2
    again = select((path, revised), tmp_path, provider, keywords="gum and rubber")
    assert again["query_repair"]["inference"]["cache_hit"]
    assert again["inference"]["cache_hit"]
    assert len(provider.requests) == 2


def test_no_hits_without_supported_repair_keeps_explicit_outcome(library, tmp_path):
    provider = RepairingProvider([])
    result = select(library, tmp_path, provider, keywords="spaceship")
    assert result["status"] == "no_hits"
    assert result["query_repair"]["status"] == "needs_brief"
    assert len(provider.requests) == 1


def test_blind_planned_query_is_not_repaired(library, tmp_path):
    # Planned queries are informed when the transcript fits; repair is kept for manual keywords.
    class Planning(RepairingProvider):
        def generate(self, request, repair_hint=None):
            if "failed_queries" not in request.storyboard and not self.requests:
                self.requests.append(request)
                return json.dumps(dict(status="ready", queries=["missing"], explanation="Initial search."))
            return super().generate(request, repair_hint)

    provider = Planning(["threat"])
    result = select(library, tmp_path, provider, keywords=None, full_transcript=False)
    assert result["status"] == "no_hits" and result["query_mode"] == "blind"
    assert "query_repair" not in result
    assert len(provider.requests) == 1


def test_cancellation_after_query_repair_prevents_selection(library, tmp_path):
    provider = RepairingProvider(["threat"])

    def cancel_after_repair():
        if provider.requests:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        select(library, tmp_path, provider, keywords="spaceship", check_cancelled=cancel_after_repair)
    assert len(provider.requests) == 1


def test_oversized_repair_evidence_has_no_model_call(library, tmp_path):
    from clipflow.dialogue.store import get_transcript

    path, tid = library
    with closing(sqlite3.connect(path)) as connection:
        original = get_transcript(connection, tid)
        original.segments[5].text = "語" * 9_000
        revised = save_transcript(connection, "source", original)
    provider = RepairingProvider(["threat"])
    result = select((path, revised), tmp_path, provider, keywords="spaceship")
    assert result["status"] == "no_hits"
    assert result["query_repair"]["status"] == "evidence_too_large"
    assert not provider.requests


def test_repair_uses_existing_budget_and_closes_catalog(library, tmp_path, monkeypatch):
    from clipflow.application import dialogue_retrieval as service
    from clipflow.application.editing.job import CatalogJob, _BudgetExhausted

    connections = []
    original = service.SourceCatalog

    class Catalog(original):
        def __enter__(self):
            connections.append(self.connection)
            return super().__enter__()

    class Inspecting(RepairingProvider):
        def generate(self, request, repair_hint=None):
            for connection in connections:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connection.execute("SELECT 1")
            return super().generate(request, repair_hint)

    monkeypatch.setattr(service, "SourceCatalog", Catalog)
    directory = tmp_path / "job"
    job = CatalogJob(directory, directory / "state.json", dict(attempts=[], stages={}, published={}))
    provider = Inspecting(["threat"])
    with pytest.raises(_BudgetExhausted):
        select(library, tmp_path, job.budgeted_provider(provider, 1), keywords="spaceship")
    result = select(library, tmp_path, job.budgeted_provider(provider, 2), keywords="spaceship")
    assert result["status"] == "candidates_ready"
    assert result["query_repair"]["inference"]["cache_hit"]
    assert len(provider.requests) == 2


def test_unknown_revision_fails_without_dispatch(library, tmp_path):
    provider = Provider()
    with pytest.raises(ValueError, match="revision does not exist"):
        select(library, tmp_path, provider, transcript_ids=["missing"])
    assert not provider.requests


def test_connections_close_before_provider_runs(library, tmp_path, monkeypatch):
    from clipflow.application import dialogue_retrieval as service

    original = service.SourceCatalog
    connections = []

    class Catalog(original):
        def __enter__(self):
            connections.append(self.connection)
            return super().__enter__()

    class Inspecting(Provider):
        def generate(self, request, repair_hint=None):
            for connection in connections:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connection.execute("SELECT 1")
            return super().generate(request, repair_hint)

    monkeypatch.setattr(service, "SourceCatalog", Catalog)
    assert select(library, tmp_path, Inspecting())["status"] == "candidates_ready"


def test_corrupted_original_is_rejected_before_dispatch(library, tmp_path):
    path, _ = library
    with closing(sqlite3.connect(path)) as connection:
        document = json.loads(connection.execute("SELECT original_json FROM transcripts").fetchone()[0])
        document["segments"][5]["text"] = "Changed original."
        connection.execute("UPDATE transcripts SET original_json=?", (json.dumps(document),))
        connection.commit()
    provider = Provider()
    with pytest.raises(ValueError, match="revision changed"):
        select(library, tmp_path, provider)
    assert not provider.requests


def test_budget_wrapper_is_not_reset_and_cache_hit_works_with_zero_budget(library, tmp_path):
    from clipflow.application.editing.job import CatalogJob, _BudgetExhausted

    directory = tmp_path / "job"
    job = CatalogJob(directory, directory / "state.json", dict(attempts=[], stages={}, published={}))
    provider = Provider()
    select(library, tmp_path, job.budgeted_provider(provider, 1))
    assert len(job.state["attempts"]) == 1
    assert select(library, tmp_path, job.budgeted_provider(provider, 0))["inference"]["cache_hit"]
    with pytest.raises(_BudgetExhausted):
        select(library, tmp_path, job.budgeted_provider(provider, 0), brief="Different brief.")
    assert len(provider.requests) == 1


def test_cancellation_and_provider_failure_propagate(library, tmp_path):
    def cancel():
        raise RuntimeError("cancelled")

    provider = Provider()
    with pytest.raises(RuntimeError, match="cancelled"):
        select(library, tmp_path, provider, check_cancelled=cancel)
    assert not provider.requests

    class Failing(Provider):
        def generate(self, request, repair_hint=None):
            raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        select(library, tmp_path, Failing())


def test_invalid_model_references_are_not_empty_outcomes(library, tmp_path):
    class Invalid(Provider):
        def generate(self, request, repair_hint=None):
            return json.dumps(dict(status="ready", moments=[candidate("missing")]))

    with pytest.raises(ValueError, match="not supplied"):
        select(library, tmp_path, Invalid())


def test_query_planning_uses_source_metadata_then_cached_selection(library, tmp_path):
    class Planning(Provider):
        def generate(self, request, repair_hint=None):
            if request.response_schema.__name__ == "DialogueQueryPlan":
                self.requests.append(request)
                assert request.storyboard["sources"][0]["language"] == "en"
                assert "segments" not in json.dumps(request.storyboard)
                return json.dumps(
                    dict(status="ready", queries=["threat", "nonmatching"], explanation="Threat vocabulary")
                )
            return super().generate(request, repair_hint)

    provider = Planning()
    result = select(library, tmp_path, provider, keywords=None, full_transcript=False)
    assert result["status"] == "candidates_ready" and len(provider.requests) == 2
    assert result["queries"] == ["threat", "nonmatching"]
    assert select(library, tmp_path, provider, keywords=None, full_transcript=False)["inference"]["cache_hit"]
    assert len(provider.requests) == 2


def test_invalid_constraints_fail_before_query_planning(library, tmp_path):
    provider = Provider()
    with pytest.raises(ValueError, match="finite positive"):
        select(library, tmp_path, provider, keywords=None, voice_budget_seconds=float("nan"))
    assert not provider.requests


def test_mutating_provider_cannot_change_the_original_budget(library, tmp_path):
    class Mutating(Provider):
        def generate(self, request, repair_hint=None):
            request.storyboard["voice_budget_seconds"] = 100
            return super().generate(request, repair_hint)

    with pytest.raises(ValueError, match="mutated request evidence"):
        select(library, tmp_path, Mutating(), voice_budget_seconds=1.1)


def test_weak_brief_has_explicit_outcome_without_excerpt_selection(library, tmp_path):
    class Planning(Provider):
        def generate(self, request, repair_hint=None):
            self.requests.append(request)
            return json.dumps(dict(status="needs_brief", queries=[], explanation="Please specify a topic."))

    provider = Planning()
    result = select(library, tmp_path, provider, keywords=None, full_transcript=False, brief="Make something nice.")
    assert result["status"] == "needs_brief" and len(provider.requests) == 1


def test_oversized_evidence_is_explicit_and_has_no_excerpt_call(library, tmp_path):
    path, tid = library
    from clipflow.dialogue.store import get_transcript

    with closing(sqlite3.connect(path)) as connection:
        original = get_transcript(connection, tid)
        original.segments[5].text = "threat " * 10_000
        revised = save_transcript(connection, "source", original)
    provider = Provider()
    result = select((path, revised), tmp_path, provider)
    assert result["status"] == "evidence_too_large" and not provider.requests


def test_retrieved_dialogue_review_supports_word_subunits_and_cjk(tmp_path):
    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.story.speech_cuts import speech_cut_preferences

    analysis = SpeechAnalysis(
        file_path=str(tmp_path / "source.mp4"),
        language="ja",
        duration=12.0,
        segments=[
            SpeechSegment(text="挨拶", start=0.5, end=1.2),
            SpeechSegment(
                text="ごめんね。 約束守れなくて。",
                start=2.0,
                end=7.0,
                words=[
                    WordTimestamp(word="ごめんね。", start=2.1, end=2.9, probability=0.9),
                    WordTimestamp(word="約束", start=4.5, end=5.1, probability=0.95),
                    WordTimestamp(word="守れなくて。", start=5.1, end=6.5, probability=0.95),
                ],
            ),
        ],
    )
    video = tmp_path / "source.mp4"
    video.write_bytes(b"cjk-video")
    from clipflow.catalog.cache import fingerprint_source

    source_id = fingerprint_source(video)
    db = tmp_path / "catalog.sqlite3"
    with closing(sqlite3.connect(db)) as connection:
        migrate(connection)
        tid = save_transcript(connection, source_id, analysis)

    class SubunitProvider:
        name, model = "fixture", "cjk-subunit"

        def generate(self, request, repair_hint=None):
            assert request.storyboard["segment_subunits"][0]["units"][1]["text"] == "約束守れなくて。"
            return json.dumps(
                dict(
                    status="ready",
                    moments=[
                        dict(
                            transcript_id=tid,
                            segment_indexes=[1],
                            word_range=[1, 3],
                            meaning="Apology for failing to keep the promise.",
                            context_status="requires_context",
                            context_segment_indexes=[0],
                            context_explanation="Follows the greeting.",
                        )
                    ],
                )
            )

    review = build_dialogue_review(
        video,
        analysis,
        tmp_path / "review",
        provider=SubunitProvider(),
        cache_root=tmp_path / "cache",
        max_model_requests=1,
        export_audio=False,
        retrieval=dict(
            catalog_path=str(db),
            transcript_ids=[tid],
            keywords=None,
            brief="Find the apology about the promise.",
            target_duration_seconds=15.0,
            voice_budget_seconds=2.5,
        ),
    )
    assert review["status"] == "review_ready" and review["moment_count"] == 1
    report = json.loads((tmp_path / "review" / "moments.json").read_text(encoding="utf-8"))
    option = report["moments"][0]["option"]
    assert option["text"] == "約束守れなくて。"
    assert option["cue_id"].endswith("_1_1_w1_3")
    words_for_cue = [
        (w.start, w.end, w.word)
        for s in analysis.segments
        for w in s.words
        if w.start >= option["source_start"] - 0.05 and w.end <= option["source_end"] + 0.05
    ]
    avoid, _ = speech_cut_preferences(
        [dict(cue_id=option["cue_id"], source_start=option["source_start"], timeline_start=5.0)],
        {option["cue_id"]: words_for_cue},
    )
    assert len(avoid) == 2


def test_retrieval_shows_validated_speaker_evidence_and_rejects_foreign_revisions(
    library, tmp_path, transcript
):
    from tests.unit.dialogue.test_dialogue_retrieval_validation import _mixed_attribution

    _, tid = library
    raw = _mixed_attribution(transcript, "source").model_dump(mode="json")
    provider = Provider()
    result = select(library, tmp_path, provider, speaker_attributions={tid: raw})
    assert result["status"] == "candidates_ready"
    (context,) = provider.requests[0].storyboard["speaker_attribution"]
    assert {row["segment_index"]: row["status"] for row in context["segments"]}[5] == "mixed"

    with pytest.raises(ValueError, match="selected transcript revision"):
        select(library, tmp_path, Provider(), speaker_attributions={"other:revision": raw})
    stale = dict(raw, transcript_sha256="0" * 64)
    with pytest.raises(ValueError):
        select(library, tmp_path, Provider(), speaker_attributions={tid: stale})



def test_review_with_retrieval_passes_speaker_evidence_to_the_model(tmp_path, transcript):
    from tests.unit.dialogue.test_dialogue_retrieval_validation import _mixed_attribution

    from clipflow.application.dialogue_reviews import build_dialogue_review
    from clipflow.catalog.cache import fingerprint_source

    video = tmp_path / "source.mp4"
    video.write_bytes(b"speaker-video")
    source_id = fingerprint_source(video)
    analysis = transcript.model_copy(update={"file_path": str(video)})
    db = tmp_path / "catalog.sqlite3"
    with closing(sqlite3.connect(db)) as connection:
        migrate(connection)
        tid = save_transcript(connection, source_id, analysis)

    class FullWindowProvider(Provider):
        def generate(self, request, repair_hint=None):
            self.requests.append(request)
            return json.dumps(dict(status="ready", moments=[candidate(tid, (5,))]))

    provider = FullWindowProvider()
    review = build_dialogue_review(
        video,
        analysis,
        tmp_path / "review",
        provider=provider,
        cache_root=tmp_path / "cache",
        max_model_requests=1,
        export_audio=False,
        speaker_attribution=_mixed_attribution(analysis, source_id).model_dump(mode="json"),
        retrieval=dict(
            catalog_path=str(db),
            transcript_ids=[tid],
            keywords=None,
            brief="Find a complete thought.",
            target_duration_seconds=15.0,
            voice_budget_seconds=2.5,
        ),
    )
    assert review["status"] == "review_ready"
    (context,) = provider.requests[0].storyboard["speaker_attribution"]
    assert context["transcript_id"] == tid
