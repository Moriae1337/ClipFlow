"""Package original dialogue evidence within explicit size limits."""

import json

from clipflow.dialogue.retrieval.context import merge_context_windows


def build_evidence_pack(
    windows: list[dict],
    *,
    max_windows: int = 8,
    max_chars: int = 24_000,
) -> dict:
    """Select complete merged windows in relevance order.

    :param windows: Prepared context windows in relevance order.
    :param max_chars: Maximum compact JSON characters, including metadata.
    """
    if type(max_windows) is not int or max_windows < 1:
        raise ValueError("Window limit must be a positive integer")
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("Character limit must be a positive integer")

    merged = merge_context_windows(windows)

    def package(selected: list[dict]) -> dict:
        omitted = len(merged) - len(selected)

        if not merged:
            status = "empty"
        elif not selected:
            status = "oversized"
        elif omitted:
            status = "partial"
        else:
            status = "ready"

        return {
            "status": status,
            "windows": selected,
            "omitted_windows": omitted,
        }

    def fits(selected: list[dict]) -> bool:
        serialized = json.dumps(
            package(selected),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        return len(serialized) <= max_chars

    if not fits([]):
        raise ValueError("Character limit cannot fit evidence metadata")

    selected: list[dict] = []

    for window in merged:
        if len(selected) >= max_windows:
            break

        candidate = selected + [window]
        if fits(candidate):
            selected = candidate

    return package(selected)
