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


def test_mid_size_transcript_plans_keywords_from_its_text(tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.retrieval.prompts import INFORMED_QUERY_PLAN_PROMPT
    from clipflow.dialogue.store import save_transcript

    # Timed evidence for 400 lines exceeds 24,000 characters, but their plain text fits.
    lines = [SpeechSegment(text=f"Line {i} threat." if i == 250 else f"Line {i} calm.", start=i, end=i + 0.5)
             for i in range(400)]
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        tid = save_transcript(catalog.connection, "source", SpeechAnalysis(file_path="s.mp4", duration=401, segments=lines))
    provider = Recording()
    result = select((path, tid), tmp_path, provider, keywords=None)
    first = provider.requests[0]
    assert result["query_mode"] == "informed" and "evidence_mode" not in result
    assert first.system_prompt == INFORMED_QUERY_PLAN_PROMPT
    assert first.storyboard["sources"][0]["segments"][250] == "Line 250 threat."
    assert result["queries"] == ["threat"]
    assert 250 in provider.requests[1].storyboard["evidence"]["windows"][0]["match_segment_indexes"]
