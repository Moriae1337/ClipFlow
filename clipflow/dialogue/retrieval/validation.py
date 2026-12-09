"""Validate model references against supplied dialogue evidence."""

from clipflow.contracts.inference import ModelRequest
from clipflow.dialogue.models import RetrievedMomentSelection
from clipflow.dialogue.retrieval.prompts import (
    MUSIC_CONTEXT_PROMPT,
    RETRIEVED_MOMENT_PROMPT,
    SUBUNIT_RETRIEVAL_PROMPT,
)
from clipflow.dialogue.speakers import SPEAKER_CONTEXT_PROMPT


def validate_retrieved_references(
    request: ModelRequest,
    raw: str,
) -> RetrievedMomentSelection:
    """Validate references, not source authenticity or editorial quality.

    :param request: Request returned by prepare_retrieval_request.
    :param raw: Unmodified model response JSON.
    """
    has_subunits = "segment_subunits" in request.storyboard
    expected_prompt = (
        RETRIEVED_MOMENT_PROMPT
        + (MUSIC_CONTEXT_PROMPT if request.storyboard.get("version") == 2 else "")
        + (SPEAKER_CONTEXT_PROMPT if "speaker_attribution" in request.storyboard else "")
        + (SUBUNIT_RETRIEVAL_PROMPT if has_subunits else "")
    )
    if (
        request.response_schema is not RetrievedMomentSelection
        or request.system_prompt != expected_prompt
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

    allowed_subunits: dict[tuple[str, int], set[tuple[int, int]]] = {}
    for item in request.storyboard.get("segment_subunits", ()):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("transcript_id"), str)
            or type(item.get("segment_index")) is not int
        ):
            raise ValueError("Unexpected retrieval request recipe")
        ranges: set[tuple[int, int]] = set()
        for unit in item.get("units", ()):
            wr = unit.get("word_range") if isinstance(unit, dict) else None
            if not isinstance(wr, list) or len(wr) != 2 or any(type(i) is not int for i in wr):
                raise ValueError("Unexpected retrieval request recipe")
            ranges.add((wr[0], wr[1]))
        allowed_subunits[(item["transcript_id"], item["segment_index"])] = ranges

    selection = RetrievedMomentSelection.model_validate_json(raw)
    if (selection.status == "ready") != bool(selection.moments):
        raise ValueError("Selection status and moments disagree")

    seen = set()
    moments = []

    for proposal in selection.moments:
        if proposal.transcript_id not in supplied:
            # Live 5b4c: Gemma 4 E4B copied the id only up to its ':'; a single supplied id starting so is unambiguous.
            matches = [t for t in supplied if proposal.transcript_id and t.startswith(proposal.transcript_id)]
            if len(matches) == 1:
                proposal = proposal.model_copy(update={"transcript_id": matches[0]})
        # Live 26e4b06a: standalone moments came back with nearby segments listed as context;
        # the status is the verdict, so the stray list is dropped instead of failing the run.
        if proposal.context_status == "standalone" and proposal.context_segment_indexes:
            proposal = proposal.model_copy(update={"context_segment_indexes": []})
        moments.append(proposal)
        windows = supplied.get(proposal.transcript_id)
        if windows is None:
            raise ValueError(f"Selected transcript was not supplied; use one of: {', '.join(supplied)}")

        indexes = proposal.segment_indexes
        if indexes != list(range(indexes[0], indexes[-1] + 1)):
            raise ValueError("Selected segments must be contiguous")
        if not any(set(indexes) <= window for window in windows):
            raise ValueError("Excerpt must fit inside one supplied window")

        word_range = (
            (proposal.word_range[0], proposal.word_range[1]) if proposal.word_range is not None else None
        )
        if word_range is not None and (
            len(indexes) != 1
            or word_range not in allowed_subunits.get((proposal.transcript_id, indexes[0]), ())
        ):
            raise ValueError("Selected word range was not supplied")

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

        key = (proposal.transcript_id, tuple(indexes), word_range)
        if key in seen:
            raise ValueError("Duplicate retrieved excerpt")
        seen.add(key)

    return selection.model_copy(update={"moments": moments})
