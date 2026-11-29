"""Keep two near-identical shots from playing back to back."""

# Live 33c6c1bb clips 43/44 scored 0.74 and 8578d5b4 clips 75/76 0.94; distinct neighbours stayed <= 0.61.
NEAR_COPY_SIMILARITY = 0.7


def near_copy(a, b) -> bool:
    """Whether any thumbnail pair of two shots correlates at least ``NEAR_COPY_SIMILARITY``."""
    return a is not None and b is not None and float((a @ b.T).max()) >= NEAR_COPY_SIMILARITY


def swap_near_copies(proposal: dict, options: list, similar) -> tuple:
    """Swap the later of two adjacent near copies for an unused option of its need that holds as long.

    A copy without such a spare stays; nothing is rejected.
    :param options: Per-part ``{shot_id, capacity}`` options in rank order.
    :param similar: ``(shot_id, shot_id) -> bool``.
    :returns: The updated proposal and one record per swap.
    """
    ids, caps, swaps = list(proposal["shot_ids"]), list(proposal["capacities"]), []
    for i in range(1, len(ids)):
        if not similar(ids[i - 1], ids[i]):
            continue
        spare = next((o for o in options[i] if o["shot_id"] not in ids and o["capacity"] >= caps[i] - 1e-6
                      and not similar(ids[i - 1], o["shot_id"])
                      and (i + 1 == len(ids) or not similar(o["shot_id"], ids[i + 1]))), None)
        if spare is not None:
            swaps.append(dict(part_index=i, near_copy=ids[i], replacement=spare["shot_id"]))
            ids[i], caps[i] = spare["shot_id"], spare["capacity"]
    return dict(proposal, shot_ids=ids, capacities=caps), swaps
