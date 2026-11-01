"""Prepare and validate a bounded source-language keyword plan."""

import json
from copy import deepcopy

from clipflow.contracts.inference import ModelRequest
from clipflow.dialogue.models import DialogueQueryPlan
from clipflow.dialogue.retrieval.lexical import compile_keyword_query
from clipflow.dialogue.retrieval.prompts import QUERY_PLAN_PROMPT


def prepare_query_plan(brief: str, sources: list[dict]) -> ModelRequest:
    """Provide source identities and languages without attaching transcript text."""
    if not isinstance(brief, str) or not brief.strip() or len(brief) > 2_000:
        raise ValueError("Brief must contain 1–2000 characters")
    if not sources or len(sources) > 50:
        raise ValueError("Keyword planning supports 1–50 explicit transcript revisions")
    if len(json.dumps(sources, ensure_ascii=False, allow_nan=False)) > 12_000:
        raise ValueError("Source metadata exceeds keyword-planning budget")
    return ModelRequest(
        QUERY_PLAN_PROMPT, dict(version=1, brief=brief, sources=deepcopy(sources)), [], DialogueQueryPlan
    )


def validate_query_plan(raw: str) -> DialogueQueryPlan:
    """Reject malformed plans rather than silently scanning the whole source."""
    plan = DialogueQueryPlan.model_validate_json(raw)
    if (plan.status == "ready") != bool(plan.queries):
        raise ValueError("Query-plan status and queries disagree")
    for query in plan.queries:
        compile_keyword_query(query)
    return plan
