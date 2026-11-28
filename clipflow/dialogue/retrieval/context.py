"""Read original speech surrounding a retrieved segment."""

from copy import deepcopy

from clipflow.dialogue.store import get_segments

UTTERANCE_GAP_SECONDS = 1.0
MAX_UTTERANCE_EXTENSION = 4


def get_context_window(
    connection,
    transcript_id: str,
    segment_index: int,
) -> dict:
    """Read a match, two neighbors on each side, and the rest of any phrase cut at an edge.

    Edges grow while the neighboring segment is less than 1 s away, by at most four segments.
    """
    if not isinstance(transcript_id, str) or not transcript_id.strip():
        raise ValueError("Provide a transcript ID")
    if type(segment_index) is not int or segment_index < 0:
        raise ValueError("Provide a nonnegative integer segment index")

    start = max(0, segment_index - 2)
    stop = segment_index + 3

    rows = get_segments(
        connection,
        transcript_id,
        max(0, start - 1 - MAX_UTTERANCE_EXTENSION),
        stop + 1 + MAX_UTTERANCE_EXTENSION,
    )
    by_index = {row["segment_index"]: row for row in rows}
    # Finish the spoken phrase at both edges: neighbours closer than 1 s belong to it.
    for _ in range(MAX_UTTERANCE_EXTENSION):
        last, following = by_index.get(stop - 1), by_index.get(stop)
        if not last or not following or following["start"] - last["end"] >= UTTERANCE_GAP_SECONDS:
            break
        stop += 1
    for _ in range(MAX_UTTERANCE_EXTENSION):
        first, previous = by_index.get(start), by_index.get(start - 1)
        if not first or not previous or first["start"] - previous["end"] >= UTTERANCE_GAP_SECONDS:
            break
        start -= 1

    if not any(row["segment_index"] == segment_index for row in rows):
        raise ValueError("The requested transcript segment does not exist")

    segments = [row for row in rows if start <= row["segment_index"] < stop]

    return {
        "transcript_id": transcript_id,
        "match_segment_indexes": [segment_index],
        "context_segment_indexes": [
            row["segment_index"] for row in segments if row["segment_index"] != segment_index
        ],
        "segments": segments,
        "clipped_before": any(row["segment_index"] < start for row in rows),
        "clipped_after": any(row["segment_index"] >= stop for row in rows),
    }


def full_transcript_window(connection, transcript_id: str) -> dict:
    """Return every segment of one revision as a single window with no search hits."""
    if not isinstance(transcript_id, str) or not transcript_id.strip():
        raise ValueError("Provide a transcript ID")
    rows = get_segments(connection, transcript_id, 0, 1_000_000)
    if not rows:
        raise ValueError("The selected transcript has no segments")
    return {
        "transcript_id": transcript_id,
        "match_segment_indexes": [],
        "context_segment_indexes": [row["segment_index"] for row in rows],
        "segments": rows,
        "clipped_before": False,
        "clipped_after": False,
    }


def merge_context_windows(windows: list[dict]) -> list[dict]:
    """Merge overlapping prepared windows within each transcript revision.

    :param windows: Results from get_context_window, in relevance order.
    :returns: Merged windows ordered by their earliest input position.
    """
    ordered = sorted(
        enumerate(windows),
        key=lambda item: (
            item[1]["transcript_id"],
            item[1]["segments"][0]["segment_index"],
        ),
    )
    groups: list[tuple[int, dict]] = []

    for priority, original in ordered:
        incoming = deepcopy(original)

        if not groups:
            groups.append((priority, incoming))
            continue

        previous_priority, previous = groups[-1]
        same_transcript = previous["transcript_id"] == incoming["transcript_id"]
        overlaps = incoming["segments"][0]["segment_index"] <= previous["segments"][-1]["segment_index"]

        if not same_transcript or not overlaps:
            groups.append((priority, incoming))
            continue

        rows = {row["segment_index"]: row for row in previous["segments"]}
        for row in incoming["segments"]:
            index = row["segment_index"]
            if index in rows and rows[index] != row:
                raise ValueError("Conflicting evidence for the same segment")
            rows[index] = row

        if incoming["segments"][-1]["segment_index"] > previous["segments"][-1]["segment_index"]:
            previous["clipped_after"] = incoming["clipped_after"]

        matches = sorted(set(previous["match_segment_indexes"]) | set(incoming["match_segment_indexes"]))
        previous["segments"] = [rows[index] for index in sorted(rows)]
        previous["match_segment_indexes"] = matches
        previous["context_segment_indexes"] = [index for index in sorted(rows) if index not in matches]
        if "conversation_starts" in previous or "conversation_starts" in incoming:
            previous["conversation_starts"] = sorted(
                set(previous.get("conversation_starts", [])) | set(incoming.get("conversation_starts", []))
            )
        groups[-1] = (min(previous_priority, priority), previous)

    return [window for _, window in sorted(groups, key=lambda item: item[0])]
