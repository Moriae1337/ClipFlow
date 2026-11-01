"""Validate model references against supplied dialogue evidence."""

from clipflow.contracts.inference import ModelRequest
from clipflow.dialogue.models import RetrievedMomentSelection
from clipflow.dialogue.retrieval.prompts import MUSIC_CONTEXT_PROMPT, RETRIEVED_MOMENT_PROMPT


def validate_retrieved_references(
    request: ModelRequest,
    raw: str,
) -> RetrievedMomentSelection:
    """Validate references, not source authenticity or editorial quality.

    :param request: Request returned by prepare_retrieval_request.
    :param raw: Unmodified model response JSON.
    """
    if (
        request.response_schema is not RetrievedMomentSelection
        or request.system_prompt
        != RETRIEVED_MOMENT_PROMPT + (MUSIC_CONTEXT_PROMPT if request.storyboard.get("version") == 2 else "")
        or type(request.storyboard.get("version")) is not int
        or request.storyboard.get("version") not in (1, 2)
    ):
        raise ValueError("Unexpected retrieval request recipe")

    supplied: dict[str, list[set[int]]] = {}
    for window in request.storyboard["evidence"]["windows"]:
        supplied_indexes = {row["segment_index"] for row in window["segments"]}
        supplied.setdefault(window["transcript_id"], []).append(supplied_indexes)

    if not supplied:
        raise ValueError("Retrieval request contains no evidence")

    selection = RetrievedMomentSelection.model_validate_json(raw)
    if (selection.status == "ready") != bool(selection.moments):
        raise ValueError("Selection status and moments disagree")

    seen = set()

    for proposal in selection.moments:
        windows = supplied.get(proposal.transcript_id)
        if windows is None:
            raise ValueError("Selected transcript was not supplied")

        indexes = proposal.segment_indexes
        if indexes != list(range(indexes[0], indexes[-1] + 1)):
            raise ValueError("Selected segments must be contiguous")
        if not any(set(indexes) <= window for window in windows):
            raise ValueError("Excerpt must fit inside one supplied window")

        context = proposal.context_segment_indexes
        available = set().union(*windows)
        if (
            len(set(context)) != len(context)
            or not set(context) <= available
            or set(context) & set(indexes)
            or (proposal.context_status == "requires_context" and not context)
            or (proposal.context_status == "standalone" and context)
        ):
            raise ValueError("Invalid retrieved context references")

        key = (proposal.transcript_id, tuple(indexes))
        if key in seen:
            raise ValueError("Duplicate retrieved excerpt")
        seen.add(key)

    return selection
