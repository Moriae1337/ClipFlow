"""Repair placed voice lines locally: no cut inside a word, no own shot a little off its voice."""

from clipflow.dialogue.story.line_checks import MAX_SYNC_OFFSET_SECONDS, WORD_EDGE_SECONDS

# A cut moves at most this far to reach a pause; farther would lose the beat it sits on.
MAX_CUT_NUDGE_SECONDS = 0.25


def _inside(spans, start, end) -> bool:
    return any(a - 1e-6 <= start and end <= b + 1e-6 for a, b in spans)


def repair_line_cuts(timing: dict, spans: list, words_by_cue: dict, min_hold: float) -> tuple[dict, list[dict]]:
    """Move part cuts out of spoken words and snap nearly synced own shots onto their voice.

    Sync slots stay locked. A change is kept only when every touched clip stays inside one safe span
    and keeps ``min_hold``.
    :param spans: Safe source spans per part index.
    :param words_by_cue: Source-time ``(start, end, text)`` words per cue.
    :returns: A repaired copy of ``timing`` and one record per applied repair.
    """
    placements = [dict(p) for p in timing["placements"]]
    boundaries = list(timing["boundaries"])
    slots, repairs = timing["slots"], []

    def fits(i):
        p = placements[i]
        return (p["timeline_end"] - p["timeline_start"] >= min_hold - 1e-6
                and _inside(spans[slots[i]["part_index"]], p["source_start"], p["source_end"]))

    for voice in timing["voices"]:
        shift = voice["timeline_start"] - voice["source_start"]
        words = [(a + shift, b + shift) for a, b, _ in words_by_cue.get(voice["cue_id"], ())]
        for i, p in enumerate(placements):
            if slots[i]["kind"] != "part" or p["timeline_end"] <= voice["timeline_start"] \
                    or p["timeline_start"] >= voice["timeline_end"]:
                continue
            # Own footage a little off its voice shows lips out of time; put it exactly under the voice.
            drift = (p["timeline_start"] - p["source_start"]) - shift
            if MAX_SYNC_OFFSET_SECONDS < abs(drift) < 1.0:
                before = dict(p)
                p["source_start"], p["source_end"] = p["source_start"] + drift, p["source_end"] + drift
                if fits(i):
                    repairs.append(dict(kind="sync_snap", clip=i, cue_id=voice["cue_id"], seconds=round(drift, 3)))
                else:
                    placements[i] = before
        for i in range(len(placements) - 1):
            cut = placements[i]["timeline_end"]
            if slots[i]["kind"] != "part" or slots[i + 1]["kind"] != "part" or not any(
                    a + WORD_EDGE_SECONDS < cut < b - WORD_EDGE_SECONDS for a, b in words):
                continue
            # Word edges are the pauses a cut may land on; the nearest one that is not inside a word wins.
            gaps = sorted({round(t, 6) for a, b in words for t in (a, b)
                           if abs(t - cut) <= MAX_CUT_NUDGE_SECONDS
                           and not any(x + WORD_EDGE_SECONDS < t < y - WORD_EDGE_SECONDS for x, y in words)},
                          key=lambda t: abs(t - cut))
            for gap in gaps:
                left, right = dict(placements[i]), dict(placements[i + 1])
                move = gap - cut
                placements[i].update(timeline_end=gap, source_end=left["source_end"] + move)
                placements[i + 1].update(timeline_start=gap, source_start=right["source_start"] + move)
                if fits(i) and fits(i + 1):
                    # Boundaries are the same cut times, stored apart; keep them in step.
                    boundaries = [gap if abs(b - cut) < 1e-6 else b for b in boundaries]
                    repairs.append(dict(kind="cut_nudge", clip=i + 1, cue_id=voice["cue_id"], seconds=round(move, 3)))
                    break
                placements[i], placements[i + 1] = left, right
    return dict(timing, placements=placements, boundaries=boundaries), repairs


def join_own_shot_pieces(timing: dict, spans: list, ids: list) -> tuple[dict, list[dict]]:
    """Make a part that shows its neighbouring sync slot's shot continue that shot seamlessly.

    Live 73b64c1c: the same shot jumped 0.57 s ahead into a sync, and rewound 2 s after one.
    Cuts keep their timeline times; a piece is moved only inside one safe span.
    :param ids: Shot id per part index.
    :returns: A repaired copy of ``timing`` and one record per joined piece.
    """
    placements = [dict(p) for p in timing["placements"]]
    slots, joins = timing["slots"], []
    for i, slot in enumerate(slots):
        if slot["kind"] != "sync":
            continue
        sync = placements[i]
        for j, after in ((i + 1, True), (i - 1, False)):
            if not 0 <= j < len(slots) or slots[j]["kind"] != "part" or ids[slots[j]["part_index"]] != slot["shot_id"]:
                continue
            p, length = placements[j], placements[j]["source_end"] - placements[j]["source_start"]
            start = sync["source_end"] if after else sync["source_start"] - length
            if _inside(spans[slots[j]["part_index"]], start, start + length) and abs(start - p["source_start"]) > 1e-6:
                joins.append(dict(kind="own_shot_join", clip=j, seconds=round(start - p["source_start"], 3)))
                p["source_start"], p["source_end"] = start, start + length
    return dict(timing, placements=placements), joins
