"""Query plans stay bounded and cannot turn failures into hidden full scans."""

import json

import pytest

from clipflow.dialogue.retrieval.planning import prepare_query_plan, validate_query_plan


@pytest.mark.parametrize(
    "data",
    [
        dict(status="ready", queries=[], explanation="No queries"),
        dict(status="needs_brief", queries=["die"], explanation="Contradiction"),
        dict(status="ready", queries=["!"], explanation="No words"),
        dict(status="ready", queries=["x" * 65], explanation="Too long"),
        dict(status="ready", queries=["a", "b", "c", "d"], explanation="Too many"),
    ],
)
def test_invalid_query_plans_are_errors(data):
    with pytest.raises(ValueError):
        validate_query_plan(json.dumps(data))


def test_query_request_isolates_metadata_and_avoids_transcript_text():
    sources = [dict(transcript_id="source:digest", language="en")]
    request = prepare_query_plan("Find a threat.", sources)
    sources[0]["language"] = "changed"
    assert request.storyboard["sources"][0]["language"] == "en"
    assert set(request.storyboard) == {"version", "brief", "sources"}
