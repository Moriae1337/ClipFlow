"""Find where an edit may end on the music: phrase ends, bar starts or strong beats, without a model."""

from __future__ import annotations

import statistics
from typing import Any, Dict, Optional, Sequence, Tuple

from clipflow.music.constants import BAR_CONFIDENCE, END_WINDOW_SECONDS, PHRASE_DROP_DB, STRONG_BEAT_SHARE


def bar_phase(accents: Sequence[float]) -> Tuple[int, float]:
    """Return which of four beat offsets starts bars and its relative accent margin over the runner-up.

    :param accents: Accent score of every beat in song order.
    :returns: ``(phase, margin)``; beat ``i`` starts a bar when ``i % 4 == phase``. Margin 0 means unknown.
    """
    means = []
    for phase in range(4):
        picked = accents[phase::4]
        means.append(sum(picked) / len(picked) if picked else 0.0)
    order = sorted(range(4), key=lambda p: -means[p])
    best, runner = means[order[0]], means[order[1]]
    return order[0], (best - runner) / best if best > 0 else 0.0


def _mean_energy(samples: Sequence[Any], start: float, end: float) -> Optional[float]:
    """Return the overlap-weighted mean ``energy_db`` of activity samples over ``[start, end)``."""
    weight = total = 0.0
    for s in samples:
        overlap = min(s.end, end) - max(s.start, start)
        if overlap > 0:
            weight += overlap
            total += overlap * s.energy_db
    return total / weight if weight else None


def end_candidates(music: Any, activity: Any) -> Dict[str, Any]:
    """List song times an edit may end on, with the bar phase they came from.

    Bars start on the beat offset with the highest mean accent (bass plus attack); a bar start where the
    next bar is ``PHRASE_DROP_DB`` quieter than the previous one is a phrase end. When the phase margin is
    under ``BAR_CONFIDENCE`` no bars are offered: beats with such a fall are phrase ends, the strongest
    ``STRONG_BEAT_SHARE`` of beats the rest.

    :returns: ``phase``, ``margin``, ``bars_known`` and ``candidates``, each ``{time, kind, drop_db}`` with
        ``kind`` "phrase", "bar" or "beat" in song seconds.
    """
    beats = sorted(music.beats, key=lambda b: b.time)
    times = [b.time for b in beats]
    if len(times) < 8:
        return dict(phase=0, margin=0.0, bars_known=False, candidates=[])
    phase, margin = bar_phase([b.accent_score for b in beats])
    bar = 4 * statistics.median(b - a for a, b in zip(times, times[1:]))
    known = margin >= BAR_CONFIDENCE

    def drop(t):
        before = _mean_energy(activity.samples, t - bar, t)
        after = _mean_energy(activity.samples, t, t + bar)
        return before - after if before is not None and after is not None else 0.0

    candidates = []
    if known:
        for t in times[phase::4]:
            fall = drop(t)
            candidates.append(dict(time=round(t, 3), kind="phrase" if fall >= PHRASE_DROP_DB else "bar",
                                   drop_db=round(fall, 1)))
    else:
        # victim.mp3 (rap, 2% phase margin) still falls 4 dB at its 45 s section change: an energy fall
        # marks a phrase end on any beat even when the bar phase is unknown.
        floor = sorted((b.accent_score for b in beats), reverse=True)[max(0, int(len(beats) * STRONG_BEAT_SHARE) - 1)]
        falls = [drop(t) for t in times]
        for i, b in enumerate(beats):
            # Bar-long windows see one fall on several neighbouring beats; the steepest of them is the edge.
            peak = falls[i] >= max(falls[max(0, i - 1) : i + 2])
            phrase = falls[i] >= PHRASE_DROP_DB and peak
            if phrase or b.accent_score >= floor:
                candidates.append(dict(time=round(b.time, 3), kind="phrase" if phrase else "beat",
                                       drop_db=round(falls[i], 1)))
    return dict(phase=phase, margin=round(margin, 3), bars_known=known, candidates=candidates)


def snap_end(target: float, candidates: Sequence[Dict[str, Any]], *, earliest: float, latest: float,
             window: float = END_WINDOW_SECONDS) -> Tuple[float, str]:
    """Move an edit's end to the nearest phrase end, else bar start, else strong beat within ``window`` s.

    :param earliest: First allowed end, e.g. the last chapter's start plus some music.
    :param latest: Last allowed end, the song's end.
    :returns: The end in song seconds and why it was chosen; ``target`` unchanged when nothing fits.
    """
    near = [c for c in candidates
            if abs(c["time"] - target) <= window + 1e-9 and earliest <= c["time"] <= latest]
    for kind in ("phrase", "bar", "beat"):
        found = [c for c in near if c["kind"] == kind]
        if found:
            best = min(found, key=lambda c: abs(c["time"] - target))
            reason = {"phrase": f"phrase end: the music falls {best['drop_db']:g} dB after it",
                      "bar": "bar start; no phrase end within reach",
                      "beat": "strong beat; the song's bars are unsure"}[kind]
            return best["time"], reason
    return target, f"kept: no phrase end, bar or strong beat within {window:g} s"
