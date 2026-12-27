"""Compare song windows against a fixed picture selection without retiming it."""

from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from clipflow.core.contracts.retiming import playback_duration
from clipflow.core.contracts.time_map import TimeMap


class PictureTiming(BaseModel):
    """Use playback seconds from the selected picture start, or supply a source clock."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    peak: StrictFloat = Field(ge=0)
    preparation_start: Optional[StrictFloat] = None
    reaction_end: Optional[StrictFloat] = None
    source_start: Optional[StrictFloat] = Field(default=None, ge=0)
    speed: Optional[StrictFloat] = Field(default=None, gt=0)
    time_map: Optional[TimeMap] = None
    accents: Optional[list[StrictFloat]] = Field(default=None, min_length=1)
    line_seconds: Optional[StrictFloat] = Field(default=None, gt=0)

    def playback(self, duration: float) -> dict:
        """Resolve the local peak and whether the two visible edges survive the fixed trim."""
        if self.time_map is not None:
            if self.source_start is not None or self.speed is not None:
                raise ValueError("Use time_map alone for mapped source times.")
            first, last = self.time_map.keyframes[0], self.time_map.keyframes[-1]
            if first.at != 0 or abs(last.at - duration) > 1e-9:
                raise ValueError("Time map must cover playback from zero to window_seconds.")
            left, right = self.time_map.source_range
            peak = self.time_map.timeline_at(self.peak)
        else:
            if self.speed is not None and self.source_start is None:
                raise ValueError("Supply source_start with speed, or give playback seconds directly.")
            left = self.source_start or 0.0
            right = left + duration * (self.speed or 1.0)
            if self.peak < left:
                raise ValueError("Peak precedes the selected picture.")
            peak = playback_duration(self.peak - left, self.speed or 1.0) if self.peak > left else 0.0
        if not left <= self.peak < right or not 0 <= peak < duration:
            raise ValueError("Peak must be inside the picture before its exclusive end.")
        if self.preparation_start is not None and self.preparation_start > self.peak:
            raise ValueError("Preparation must start at or before the peak.")
        if self.reaction_end is not None and self.reaction_end <= self.peak:
            raise ValueError("Reaction must end after the peak.")
        if self.accents is not None and (min(self.accents) < 0 or len(set(self.accents)) != len(self.accents)):
            raise ValueError("Choose distinct nonnegative accent times in song seconds.")
        return dict(peak_playback_s=peak,
                    cuts_preparation=None if self.preparation_start is None else self.preparation_start < left,
                    cuts_reaction=None if self.reaction_end is None else self.reaction_end > right)


def _room(start, at, end, result, seconds, vocals, power):
    """Compare complete post-accent pauses and marked vocal overlap within this cut."""
    import numpy as np

    pauses = result["pauses"]
    before = [(max(start, row["start"]), min(at, row["end"])) for row in pauses
              if row["start"] < at and row["end"] > start]
    available = [(max(at, row["start"]), min(end, row["end"])) for row in pauses
                 if row["start"] < end and row["end"] > at]
    longest = max(available, key=lambda pair: pair[1] - pair[0], default=None)
    previous = max(before, key=lambda pair: pair[1] - pair[0], default=None)
    room = dict(longest_pause_before=list(previous) if previous else None,
                longest_pause_after=list(longest) if longest else None)
    if seconds is None:
        return room
    if end - at + 1e-9 < seconds:
        return dict(room, line_after=None, reason_line="Line exceeds remaining picture time.")

    # A pause takes priority over low power. Keep fractional boundaries for short exact fits.
    spans = [(a, b) for a, b in available if b - a + 1e-9 >= seconds]
    starts = []
    for a, b in spans or [(at, end)]:
        starts.extend([a, max(a, b - seconds)])
        if not spans:
            starts.extend(i / 50 for i in range(math.ceil(a * 50), math.floor((b - seconds) * 50) + 1))
        for x, y in vocals:
            starts.extend(t for t in (x - seconds, x, y - seconds, y) if a <= t <= b - seconds)
    times = np.unique(starts)
    overlap = np.zeros_like(times)
    for a, b in vocals:
        overlap += np.maximum(0, np.minimum(times + seconds, b) - np.maximum(times, a))
    ticks = (times - result["context"]["analyzed"][0]) * 50
    grid = np.arange(len(power))
    costs = (np.interp(ticks + seconds * 50, grid, power) - np.interp(ticks, grid, power)) / (seconds * 50)
    attacks = sorted(a["at"] for a in result["attacks"])
    counts = np.searchsorted(attacks, times + seconds) - np.searchsorted(attacks, times)
    index = np.lexsort((times, np.zeros_like(costs) if spans else costs, counts, np.round(overlap, 9)))[0]
    chosen = float(times[index])
    room["line_after"] = dict(start=chosen, end=chosen + seconds, in_pause=bool(spans),
                              attack_count=int(counts[index]), mid_power=float(costs[index]),
                              marked_vocal_overlap_s=float(overlap[index]) if vocals else None)
    return room


def compare_picture(picture, duration, result, changes, examples, vocals, energy, shares):
    """Evaluate exact anchors against decoded song bounds and the unmodified picture clock."""
    import numpy as np

    timing = picture.playback(duration)
    peak = timing["peak_playback_s"]
    options = result["windows"]["options"]
    for option in options:
        option["picture_peak_song_s"] = option["start"] + peak
    requested = picture.accents
    if requested is None:
        requested = list(dict.fromkeys(t for row in examples if row["kind"] != "trend"
                                       for t in (row["at"], row.get("alternative_at")) if t is not None))
    by_time = {row["at"]: row for row in changes}
    lower = result["range"][0]
    upper = result["decoded_end"]
    power = None
    if picture.line_seconds is not None:
        power = np.r_[0.0, np.cumsum(energy.astype(float) ** 2 * shares[:, 1])]
    rows = []
    for at in requested:
        change = by_time.get(at)
        start = round(at - peak, 12)
        end = round(start + duration, 12)
        row = dict(accent=at, required_start=start, required_end=end,
                   kind=change["kind"] if change else None,
                   reference_offsets_ms=[round((o["picture_peak_song_s"] - at) * 1000, 6) for o in options])
        rows.append(row)
        if start < lower or end > upper + 1e-9:
            row.update(fits=False, reason="Outside requested or decoded song range.")
            continue
        if change is None:
            row.update(fits=False, reason="No measured change at this time in the request.")
            continue
        before = change.get("rise_start")
        after = change.get("return_at")
        row.update(fits=True, peak_song_s=start + peak, offset_ms=round((start + peak - at) * 1000, 6),
                   cuts_sound_preparation=None if before is None else start > before,
                   cuts_sound_recovery=None if after is None else end < after)
        row.update(_room(start, at, end, result, picture.line_seconds, vocals, power))
    return dict(**timing, candidates=rows, reason=None if rows else "No measured point accents in this range.",
                note="Continuous song seconds before frame rounding. "
                "Fits checks the peak and window only. Null edges are unknown. Reference offsets follow options.")
