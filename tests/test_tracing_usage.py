from clipflow.tracing import annotate_trace, span, trace_run


def test_trace_records_span_attributes():
    """Token usage annotations remain attached to the active span."""
    with trace_run("test") as trace:
        with span("gemini"):
            annotate_trace(input_tokens=123, scene_card_count=62)

    assert trace.spans[0].attributes == {"input_tokens": 123, "scene_card_count": 62}
