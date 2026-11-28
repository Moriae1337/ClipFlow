"""Short transcripts are supplied whole instead of being searched by guessed keywords."""

import json

import pytest
from tests.test_dialogue_context import transcript as transcript
from tests.test_dialogue_retrieval_application import library as library
from tests.test_dialogue_retrieval_application import select


class Recording:
    name, model = "fixture", "full-transcript"

    def __init__(self):
        self.requests = []

    def generate(self, request, repair_hint=None):
        self.requests.append(request)
        kind = request.response_schema.__name__
        if kind == "DialogueQueryPlan":
            return json.dumps(dict(status="ready", queries=["threat"], explanation="Search for threats."))
        window = request.storyboard["evidence"]["windows"][0]
        return json.dumps(
            dict(
                status="ready",
                moments=[
                    dict(
                        transcript_id=window["transcript_id"],
                        segment_indexes=[window["segments"][0]["segment_index"]],
                        meaning="The original words.",
                        context_status="standalone",
                        context_segment_indexes=[],
                        context_explanation="Self-contained.",
                    )
                ],
            )
        )


def test_short_transcript_is_supplied_whole_without_keyword_planning(library, tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.dialogue.store import get_transcript

    provider = Recording()
    result = select(library, tmp_path, provider, keywords=None)
    assert result["evidence_mode"] == "full_transcript" and result["queries"] == []
    assert [r.response_schema.__name__ for r in provider.requests] == ["RetrievedMomentSelection"]
    window = provider.requests[0].storyboard["evidence"]["windows"][0]
    with SourceCatalog(library[0]) as catalog:
        total = len(get_transcript(catalog.connection, library[1]).segments)
    assert [row["segment_index"] for row in window["segments"]] == list(range(total))
    assert window["match_segment_indexes"] == []
    assert result["status"] == "candidates_ready"


def test_opting_out_or_manual_keywords_keep_keyword_search(library, tmp_path):
    planned = Recording()
    result = select(library, tmp_path, planned, keywords=None, full_transcript=False)
    assert "evidence_mode" not in result
    assert planned.requests[0].response_schema.__name__ == "DialogueQueryPlan"
    manual = Recording()
    select(library, tmp_path / "manual", manual, keywords="threat")
    assert [r.response_schema.__name__ for r in manual.requests] == ["RetrievedMomentSelection"]
    assert manual.requests[0].storyboard["evidence"]["windows"][0]["match_segment_indexes"]


def test_full_transcript_window_rejects_missing_revision(library):
    from clipflow.catalog import SourceCatalog
    from clipflow.dialogue.retrieval.context import full_transcript_window

    with SourceCatalog(library[0]) as catalog, pytest.raises(ValueError, match="no segments"):
        full_transcript_window(catalog.connection, "missing:revision")


def test_one_episode_transcript_is_supplied_whole(tmp_path):
    """Live 364ae26e: a 37-minute episode (45k characters) was cut to three keyword windows."""
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.store import save_transcript

    lines = [SpeechSegment(text=f"Line {i} calm.", start=i, end=i + 0.5) for i in range(500)]
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        tid = save_transcript(catalog.connection, "source", SpeechAnalysis(file_path="s.mp4", duration=501, segments=lines))
    provider = Recording()
    result = select((path, tid), tmp_path, provider, keywords=None)
    window = provider.requests[0].storyboard["evidence"]["windows"][0]
    assert result["evidence_mode"] == "full_transcript" and len(window["segments"]) == 500
    assert len(json.dumps(window, ensure_ascii=False, separators=(",", ":"))) > 24_000


def test_the_model_sees_where_conversations_start(tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.store import save_transcript

    starts = [0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 30.0, 31.0]
    lines = [SpeechSegment(text=f"Line {i}.", start=t, end=t + 0.5) for i, t in enumerate(starts)]
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        tid = save_transcript(catalog.connection, "source", SpeechAnalysis(file_path="s.mp4", duration=40, segments=lines))
    provider = Recording()
    select((path, tid), tmp_path, provider, keywords=None)
    window = provider.requests[0].storyboard["evidence"]["windows"][0]
    assert window["conversation_starts"] == [0, 4, 8]
    assert "conversation_starts" in provider.requests[0].system_prompt


def test_long_transcript_reads_a_conversation_map_then_the_picked_conversation(tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.store import save_transcript

    # 1000 lines in conversations of ten, 5 s apart: too long to read whole.
    lines = [
        SpeechSegment(text=f"Line {i} threat." if i == 255 else f"Line {i} calm.", start=t, end=t + 0.5)
        for i, t in enumerate(i + (i // 10) * 5.0 for i in range(1000))
    ]
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        tid = save_transcript(catalog.connection, "source", SpeechAnalysis(file_path="s.mp4", duration=6000, segments=lines))

    class Mapping(Recording):
        def generate(self, request, repair_hint=None):
            kind = request.response_schema.__name__
            if kind == "ConversationSummaries":
                self.requests.append(request)
                rows = request.storyboard["conversations"]
                return json.dumps(dict(summaries=[dict(conversation=r["conversation"], summary=r["lines"][0]) for r in rows]))
            if kind == "ConversationPick":
                self.requests.append(request)
                return json.dumps(dict(status="ready", explanation="The threat.", picks=[
                    dict(transcript_id=tid, conversation=250, reason="Someone is threatened.")]))
            return super().generate(request, repair_hint)

    provider = Mapping()
    result = select((path, tid), tmp_path, provider, keywords=None)
    kinds = [r.response_schema.__name__ for r in provider.requests]
    assert kinds[-2:] == ["ConversationPick", "RetrievedMomentSelection"] and "DialogueQueryPlan" not in kinds
    assert result["query_mode"] == "conversation_map" and result["conversation_picks"][0]["conversation"] == 250
    window = provider.requests[-1].storyboard["evidence"]["windows"][0]
    assert window["match_segment_indexes"] == list(range(250, 260))
    assert [r["segment_index"] for r in window["segments"]] == list(range(240, 270))
    # The map is cached next to the catalog: a second edit asks only for the pick again.
    again = Mapping()
    select((path, tid), tmp_path / "second", again, keywords=None)
    assert "ConversationSummaries" not in [r.response_schema.__name__ for r in again.requests]


def test_a_map_too_large_to_pick_from_plans_keywords_from_the_text(tmp_path, monkeypatch):
    from clipflow.application import dialogue_retrieval
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.retrieval.prompts import INFORMED_QUERY_PLAN_PROMPT
    from clipflow.dialogue.store import save_transcript

    # Timed evidence for 1000 lines exceeds 48,000 characters, but their plain text fits.
    lines = [SpeechSegment(text=f"Line {i} threat." if i == 250 else f"Line {i} calm.", start=i, end=i + 0.5)
             for i in range(1000)]
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        tid = save_transcript(catalog.connection, "source", SpeechAnalysis(file_path="s.mp4", duration=1001, segments=lines))
    monkeypatch.setattr(dialogue_retrieval, "_zoom_by_conversation_map", lambda *a: None)
    provider = Recording()
    result = select((path, tid), tmp_path, provider, keywords=None)
    first = provider.requests[0]
    assert result["query_mode"] == "informed" and "evidence_mode" not in result
    assert first.system_prompt == INFORMED_QUERY_PLAN_PROMPT
    assert first.storyboard["sources"][0]["segments"][250] == "Line 250 threat."
    assert result["queries"] == ["threat"]
    assert 250 in provider.requests[1].storyboard["evidence"]["windows"][0]["match_segment_indexes"]


class InconsistentOnce(Recording):
    """First claims a standalone line with context, as live job 70d81ce8 did; fixes it when told why."""

    def generate(self, request, repair_hint=None):
        self.hints = getattr(self, "hints", []) + [repair_hint]
        answer = json.loads(super().generate(request, repair_hint))
        if repair_hint is None and request.response_schema.__name__ == "RetrievedMomentSelection":
            segments = request.storyboard["evidence"]["windows"][0]["segments"]
            answer["moments"][0]["context_segment_indexes"] = [segments[1]["segment_index"]]
        return json.dumps(answer)


def test_an_inconsistent_moment_answer_is_asked_once_more(library, tmp_path):
    provider = InconsistentOnce()
    result = select(library, tmp_path, provider, keywords=None)
    assert result["status"] == "candidates_ready"
    assert provider.hints[0] is None
    assert "Invalid retrieved context references" in provider.hints[1]
