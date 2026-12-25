"""Select local stereo evidence on an absolute sample clock."""

import math
from bisect import bisect_left, bisect_right

import numpy as np
from scipy.fft import rfft
from scipy.signal import find_peaks


def pulse_evidence(attacks, song, tolerance_ms):
    """Relate stereo attack times to visible look_song rows without resolving competing matches."""
    times = sorted(row["at"] for row in attacks)
    tolerance = tolerance_ms / 1000

    def relate(points):
        grid = sorted(row[0] for row in points)
        matched, ambiguous = {}, set()
        for t in times:
            left = bisect_left(grid, t - tolerance - 1e-9)
            right = bisect_right(grid, t + tolerance + 1e-9)
            if left == right:
                continue
            mark = grid[left]
            if (right - left > 1 or bisect_right(times, mark + tolerance + 1e-9)
                    - bisect_left(times, mark - tolerance - 1e-9) > 1):
                ambiguous.add(t)
            else:
                matched[t] = round((t - mark) * 1000, 3)
        return matched, ambiguous

    beats = sorted(b[0] for b in song["beats"])
    intervals = np.diff(beats)
    median = float(np.median(intervals)) if len(intervals) else None
    beat, uncertain_beats = relate(song["beats"])
    onset, uncertain_onsets = relate(song["onsets"])
    return dict(
        tolerance_ms=tolerance_ms, beat_count=len(beats), matched_beats=len(beat),
        median_interval_s=median,
        interval_mad_s=float(np.median(abs(intervals - median))) if median is not None else None,
        track_reason=song["activity"]["track_reason"],
        columns=["attack_s", "attack_minus_beat_ms", "attack_minus_onset_ms", "beat_ambiguous", "onset_ambiguous"],
        rows=[[t, beat.get(t), onset.get(t), t in uncertain_beats, t in uncertain_onsets] for t in times],
    )


def context_bounds(start: float, end: float, rate: int) -> tuple[int, int]:
    """Cover the two-second preparation and recovery searches plus their boundary frames."""
    hop = rate // 50
    return max(0, math.floor(start * 50) - 110) * hop, (math.ceil(end * 50) + 110) * hop


def _anchor(pcm, index, hop):
    """Resolve an entry from digital silence, otherwise keep the RMS frame boundary."""
    if index >= 2 * hop and not pcm[index - 2 * hop:index - hop].any():
        active = np.flatnonzero(pcm[index - hop:index + hop].any(axis=1))
        if active.size:
            return int(index - hop + active[0])
    return index


def select_context(raw, pcm, origin, rate, start, end):
    """Filter classified events before ranking, retaining intersecting quiet intervals.

    Args:
        origin: First decoded sample on the song clock.
        start: Inclusive requested song second.
        end: Exclusive requested song second.
    """
    hop = rate // 50
    frames = len(pcm) // hop
    stop = (origin + frames * hop) / rate
    if min(stop, end) <= start:
        raise ValueError("No complete music frames in the requested range.")

    def points(rows):
        for row in rows:
            index = round(row["at"] * 50) * hop
            sample = origin + _anchor(pcm, index, hop)
            at = sample / rate
            if start <= at < end:
                item = dict(row, at=at, sample=sample, grid_at=(origin + index) / rate,
                            support=index >= 20 * hop and index <= (frames - 20) * hop)
                if item.get("candidate") == "kick":
                    item["candidate"] = "low attack"
                yield item

    drops = list(points(raw["drops"]))
    for row in drops:
        row["relative_strength"] = row["score"] / drops[0]["score"]
    pauses = []
    for pause in raw["pauses"]:
        a, b = ((origin + round(pause[k] * 50) * hop) / rate for k in ("start", "end"))
        if a < end and b > start:
            pauses.append(dict(start=a, end=b, crosses_start=a < start, crosses_end=b > end,
                               open_left=a == origin / rate and origin > 0, open_right=b == stop))
    return dict(
        attacks=list(points(raw["attacks"])), drops=drops[:10], pauses=pauses,
        decoded_end=min(stop, end), range=[start, end],
        context=dict(detector="stereo-rms-v1", rate=rate, hop=hop,
                     analyzed=[origin / rate, stop], file_start=origin == 0,
                     short_decode=origin + len(pcm) < context_bounds(start, end, rate)[1],
                     omitted_drops=max(0, len(drops) - 10)),
        note="Song seconds. Rank within request. Thresholds depend on analyzed context. "
             "Support requires 400 ms on both sides. A short decode may indicate EOF.",
    )


def _shares(frames, rate):
    """Measure stereo power fractions without mixing opposite phases to mono."""
    length = frames.shape[1]
    freq = np.fft.rfftfreq(length, 1 / rate)
    edges = np.searchsorted(freq, [180, 3000])
    window = np.hanning(length).astype(frames.dtype)[:, None]
    result = []
    for offset in range(0, len(frames), 100):
        spectrum = rfft(frames[offset:offset + 100] * window, axis=1)
        power = (abs(spectrum) ** 2).sum(axis=2)
        bands = np.add.reduceat(power, [0, *edges], axis=1)
        result.append(bands / np.maximum(bands.sum(axis=1, keepdims=True), 1e-12))
    return np.vstack(result)


def _switches(shares, energy):
    """Find sustained changes of dominant band with separation in at least one band."""
    windows = np.lib.stride_tricks.sliding_window_view(shares, 10, axis=0)
    med = np.median(windows, axis=2)
    low, high = windows.min(axis=2), windows.max(axis=2)
    left, right = med[:-10], med[10:]
    separated = (high[:-10] < low[10:]) | (low[:-10] > high[10:])
    source, target = left.argmax(axis=1), right.argmax(axis=1)
    changed = source != target
    above_floor = np.lib.stride_tricks.sliding_window_view(energy, 20).min(axis=1) > 1 / 32768
    indices = np.flatnonzero(changed & separated.any(axis=1) & above_floor)
    # Overlapping comparisons may flicker around one switch. Preserve opposite transitions.
    split = (np.diff(indices) >= 10) | (np.diff(source[indices]) != 0) | (np.diff(target[indices]) != 0)
    for group in np.split(indices, np.flatnonzero(split) + 1):
        if not len(group):
            continue
        # Pick one boundary in each run by the immediate two-frame contrast.
        jumps = np.linalg.norm(shares[group + 10] - shares[group + 9], axis=1)
        j = int(group[jumps.argmax()])
        yield j + 10, left[j], right[j]


def _examples(changes):
    """Keep the strongest change per kind and a second time with the same direction."""
    def direction(row):
        return int(np.argmax(row["before_bands"])), int(np.argmax(row["after_bands"]))

    def contrast(row):
        if row["kind"] == "band_switch":
            return math.dist(row["before_bands"], row["after_bands"])
        return abs(row["delta"])

    for kind in ("band_switch", "rise", "fall"):
        ranked = sorted((r for r in changes if r["kind"] == kind), key=contrast, reverse=True)
        if not ranked:
            continue
        example = ranked[0].copy()
        for other in ranked[1:]:
            if kind == "band_switch" and (direction(other) != direction(example)
                                          or abs(other["at"] - example["at"]) < 0.4 - 1e-9):
                continue
            example["alternative_at"] = other["at"]
            break
        yield example


def _trends(energy, gate, origin, rate, start, end):
    """Describe sustained monotonic RMS runs without assigning a percussive anchor."""
    signs = np.sign(np.diff(energy))
    bounds = np.r_[0, np.flatnonzero(np.diff(signs)) + 1, len(signs)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left < 10 or not signs[left]:
            continue
        a, b = (origin / rate + int(index) / 50 for index in (left, right))
        if a >= end or b <= start:
            continue
        delta = float(energy[right] - energy[left])
        threshold = gate if np.isscalar(gate) else np.max(gate[left:right + 1])
        if abs(delta) >= threshold:
            yield dict(start=a, end=b, delta=delta, open_left=bool(left == 0),
                       open_right=bool(right == len(signs)))


def _windows(energy, shares, first, stop, duration, origin, rate, changes, vocals):
    """Compare placements and retain complete quiet alternatives even when they overlap."""
    length = math.ceil(duration * 50)
    if stop - first < length:
        return dict(options=[], reason="Insufficient complete 20 ms frames for this duration.")
    if not np.any(energy[first:stop] > 1 / 32768):
        return dict(options=[], reason="No activity above the PCM floor.")
    power = energy[first:stop].astype(float) ** 2
    middle = power * shares[first:stop, 1]
    prefix = np.r_[0.0, np.cumsum(middle)]
    costs = prefix[length:] - prefix[:-length]
    options = []
    base = origin / rate + first / 50
    if vocals:
        starts = base + np.arange(len(costs)) / 50
        overlaps = np.zeros_like(starts)
        for left, right in vocals:
            overlaps += np.maximum(0, np.minimum(starts + duration, right) - np.maximum(starts, left))
        overlaps = np.round(overlaps, 9)

    def add(i, basis, *, allow_overlap=False):
        start = (origin + (first + i) * (rate // 50)) / rate
        if not allow_overlap and any(start < w["end"] and start + duration > w["start"] for w in options):
            return
        options.append(dict(start=start, end=start + duration, basis=basis,
                            mid_power=float(costs[i] / length)))
        if vocals:
            options[-1]["marked_vocal_overlap_s"] = float(overlaps[i])

    if changes:
        focus = changes[0]
        center = round((focus["at"] - base) * 50)
        position = max(0, min(len(costs) - 1, center - length // 2))
        prep = focus.get("rise_start", focus["at"])
        recovery = focus.get("return_at")
        earliest = max(0, math.floor((focus["at"] - duration - base) * 50 + 1e-9) + 1)
        if recovery is not None:
            earliest = max(earliest, math.ceil((recovery - duration - base) * 50 - 1e-9))
        latest = min(len(costs) - 1, math.floor((prep - base) * 50 + 1e-9))
        if earliest <= latest:
            position = max(earliest, min(latest, position))
        add(position, "level_trend" if focus["kind"] == "trend" else "center_change")
        if focus["kind"] != "trend":
            options[0]["change_at"] = focus["at"]
        options[0].update(cuts_preparation=options[0]["start"] > prep + 1e-9,
                          cuts_recovery=None if recovery is None else options[0]["end"] + 1e-9 < recovery)

    # An entire quiet interval can be lost if the centered candidate claims part of it.
    active = np.r_[0, np.cumsum(energy[first:stop] > 1 / 32768)]
    quiet = np.flatnonzero(active[length:] == active[:-length])
    if vocals:
        quiet = quiet[overlaps[quiet] == 0]
    if quiet.size:
        separate = quiet[abs(quiet - position) >= length] if changes else quiet
        add(int(separate[0] if separate.size else quiet[0]), "low_mid_power", allow_overlap=True)
        options[-1]["quiet"] = True
        return dict(options=options, reason="Full quiet placement available. Alternatives may overlap.")
    order = np.lexsort((costs, overlaps)) if vocals else np.argsort(costs, kind="stable")
    for i in order:
        previous = len(options)
        better = bool(vocals and options and overlaps[i] < options[0]["marked_vocal_overlap_s"])
        add(int(i), "low_vocal_overlap" if vocals else "low_mid_power", allow_overlap=better)
        if len(options) > previous:
            break
    if vocals:
        return dict(options=options, reason="Prefer less marked vocal overlap, then lower mid-band power. "
                                            "Unmarked intervals remain unknown.")
    return dict(options=options, reason="Non-overlapping windows. Mid-band power does not identify vocals.")


def describe_context(result, pcm, origin, rate, gate, *, compact, window_seconds=None, vocals=(), picture=None):
    """Add acoustic alternatives and their measured local support to a fresh cue response."""
    hop = rate // 50
    frames = pcm[:len(pcm) // hop * hop].reshape(-1, hop, 2)
    energy = np.sqrt(np.mean(frames**2, axis=(1, 2)))
    shares = _shares(frames, rate)
    start, end = result["range"]
    first = max(0, math.ceil(start * 50) - origin // hop)
    stop = min(len(energy), math.floor(end * 50) - origin // hop)
    rises = np.diff(energy, prepend=energy[0])
    changes = []

    def record(i, kind, **fields):
        index = int(i) * hop
        sample = _anchor(pcm, index, hop) if kind == "rise" else index
        at = (origin + sample) / rate
        if start <= at < end:
            before = energy[max(0, i - 10):i]
            after = energy[i:i + 10]
            if kind == "rise":
                # Follow consecutive rising frames, stopping at the first plateau or reversal.
                prior = rises[max(1, i - 100):i]
                breaks = np.flatnonzero(prior <= 0)
                lead = len(prior) - int(breaks[-1]) - 1 if breaks.size else len(prior)
                tail = energy[i:i + 101]
                back = np.flatnonzero(tail <= energy[i - 1])
                length = int(back[0]) if back.size else len(tail)
                peak = int(i) + int(tail[:length].argmax())
                fields.update(rise_start=min(at, (origin + (int(i) - lead) * hop) / rate),
                              peak_frame_start_s=(origin + peak * hop) / rate,
                              recovery_checked_until=(origin + (int(i) + min(length, len(tail) - 1)) * hop) / rate,
                              return_at=(origin + (int(i) + length) * hop) / rate if back.size else None)
            changes.append(dict(at=at, kind=kind, before_rms=float(np.median(before)),
                                after_rms=float(np.median(after)), comparison_frames=[len(before), len(after)],
                                **fields))

    for i, left, right in _switches(shares, energy):
        record(i, "band_switch", before_bands=left.tolist(), after_bands=right.tolist())
    for i in find_peaks(-rises, distance=5, prominence=gate)[0]:
        if rises[i] < 0:
            record(i, "fall", delta=float(rises[i]))

    # Preserve secondary peaks suppressed by the legacy 100 ms spacing.
    for i in find_peaks(rises, prominence=gate)[0]:
        if rises[i] > 0:
            record(i, "rise", delta=float(rises[i]))
    changes.sort(key=lambda row: row["at"])
    best = list(_examples(changes)) if compact or window_seconds is not None else []
    trends = list(_trends(energy, gate, origin, rate, start, end))
    if trends:
        strongest = max(trends, key=lambda row: abs(row["delta"]))
        result["level_trends"] = [strongest] if compact else trends
        if not best and window_seconds is not None:
            middle = (max(start, strongest["start"]) + min(end, strongest["end"])) / 2
            best = [dict(kind="trend", at=middle, rise_start=strongest["start"], return_at=strongest["end"])]
    result["context"].update(bands_hz=[180, 3000], comparison_s=0.2, changes=len(changes),
                             vocal_activity="unknown")
    if vocals:
        result["context"]["vocal_activity"] = dict(source="music_interpretation", intervals=vocals,
                                                   elsewhere="unknown")
    if window_seconds is not None:
        result["windows"] = _windows(energy, shares, first, stop, window_seconds, origin, rate, best, vocals)
        if picture is not None:
            from clipflow.source.music.placement import compare_picture

            result["windows"]["picture"] = compare_picture(
                picture, window_seconds, result, changes, best, vocals, energy, shares
            )
    if compact:
        result["context"].update(attacks=len(result["attacks"]), pauses=len(result["pauses"]),
                                 omitted_drops=result["context"]["omitted_drops"] + max(0, len(result["drops"]) - 1))
        result["attacks"] = sorted(result["attacks"], key=lambda r: -r["rise"])[:1]
        result["drops"] = result["drops"][:1]
        result["pauses"] = sorted(result["pauses"], key=lambda r: r["start"] - r["end"])[:1]
    result["changes"] = [row for row in best if row["kind"] != "trend"] if compact else changes
    return result
