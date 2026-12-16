"""Rank local evidence for editorial review without changing a cut."""

import math
import re
from itertools import groupby

import numpy as np
from scipy.signal import find_peaks

from clipflow.application.editing.shot_activity import review_activity, review_registration, surrounding_error
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.sfx_registry import SFXRegistry
from clipflow.rendering.frame_decoder import decode_frames
from clipflow.rendering.sfx import RATE, _decode
from clipflow.rendering.source_clock import SourceVideoClock


def _bands(x):
    """Fractional stereo power below 180 Hz and above 3 kHz."""
    power = (abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(axis=1)
    freq = np.fft.rfftfreq(len(x), 1 / RATE)
    total = max(power.sum(), 1e-12)
    return float(power[freq < 180].sum() / total), float(power[freq >= 3000].sum() / total)


def _music_thresholds(energy, rises):
    """Estimate the local noise floor and typical level on a two-second support."""
    from scipy.ndimage import percentile_filter

    typical = percentile_filter(energy, 80, size=101, mode="reflect")
    variation = percentile_filter(abs(rises), 50, size=101, mode="reflect")
    # Ignore fluctuations smaller than a signed 16-bit PCM step.
    floor = 1 / 32768
    gate = np.maximum.reduce([4 * variation, 0.04 * typical, np.full_like(typical, floor)])
    quiet = max(floor, float(np.quantile(energy, 0.85)) * 0.04)
    return gate, quiet, typical


def _events(pcm, start, persistence=True, adaptive=False, *, gate_only=False, all_drops=False):
    hop = RATE // 50
    frames = pcm[: len(pcm) // hop * hop].reshape(-1, hop, 2)
    if len(frames) < 45:
        raise ValueError("Use at least 0.9 s of decoded music.")
    energy = np.sqrt(np.mean(frames**2, axis=(1, 2)))
    rises = np.diff(energy, prepend=energy[0])
    gate = quiet_level = max(0.0001, 0.04 * energy.max())
    typical = np.full_like(energy, energy.max())
    if adaptive:
        gate, quiet_local, levels = _music_thresholds(energy, rises)
        if not gate_only:
            quiet_level, typical = quiet_local, levels
    peaks, _ = find_peaks(rises, distance=5, prominence=gate)
    drops, attacks, pauses = [], [], []
    for i in peaks:
        low, high = _bands(frames[i : i + 3].reshape(-1, 2))
        row = dict(
            at=start + int(i) / 50,
            rise=float(rises[i]),
            bass=low,
            treble=high,
            candidate="kick" if low > 0.55 else "bright attack" if high > 0.3 else "mid attack",
        )
        attacks.append(row)
        if 20 <= i <= len(energy) - 20:
            before = float(np.median(energy[i - 20 : i]))
            after = float(np.median(energy[i : i + 20]))
            score = float(rises[i]) * (max(0, after - before) if persistence else 1)
            if score > 0:
                earlier = energy[max(0, i - 100) : i]
                ramp = float(np.median(earlier[-10:]) - np.median(earlier[:10]))
                drops.append(
                    dict(
                        **row,
                        score=score,
                        sustained_change=after - before,
                        buildup_change=ramp,
                        buildup=ramp > 0.05 * typical[i].item(),
                    )
                )
    quiet = energy <= quiet_level
    for silent, indices in groupby(range(len(quiet)), key=quiet.__getitem__):
        ids = list(indices)
        if silent and len(ids) >= 10:
            pauses.append(dict(start=start + ids[0] / 50, end=start + (ids[-1] + 1) / 50))
    drops.sort(key=lambda d: -d["score"])
    for d in drops:
        d["relative_strength"] = d["score"] / drops[0]["score"]
    return dict(
        **({"gate": gate} if all_drops else {}),
        drops=drops if all_drops else drops[:10],
        attacks=attacks,
        pauses=pauses,
        decoded_end=start + len(frames) / 50,
        note="20 ms energy candidates. Relative strength is not a probability. Verify against look_song.",
    )


def _vocal_intervals(ws, audio, path, start, end):
    """Keep only verified, overlapping vocal times and merge duplicates on the song clock."""
    from clipflow.application.dialogue_music_reviews import music_fit_evidence

    cache = ws.contained(ws.root / path)
    if not cache.is_file() or cache.suffix.lower() != ".json":
        raise ValueError("Music interpretation must be an existing workspace JSON cache")
    try:
        evidence = music_fit_evidence(audio, start, end, interpretation_path=cache)
    except (KeyError, AttributeError, TypeError) as error:
        raise ValueError("Invalid music interpretation cache") from error
    if evidence["provenance"]["source"] != "audio_model":
        raise ValueError("Expected an observed audio interpretation")
    intervals = []
    for item in sorted(evidence["lyrics"], key=lambda row: row["start"]):
        a, b = max(start, item["start"]), min(end, item["end"])
        if a >= b:
            continue
        if intervals and intervals[-1][1] >= a:
            intervals[-1][1] = max(intervals[-1][1], b)
        else:
            intervals.append([a, b])
    return intervals


def music_cues(ws, audio, start, end, adaptive=False, view="legacy", window_seconds=None,
               pulse_tolerance_ms=None, song_reader=None, music_interpretation_path=None, picture=None):
    """Return candidate changes on the song clock."""
    if not 0 <= start < end or end - start > 120:
        raise ValueError("Use a range of at most 120 seconds.")
    if pulse_tolerance_ms is not None and (
        view == "legacy" or end - start > 30 or pulse_tolerance_ms not in (20, 40, 80) or song_reader is None
    ):
        raise ValueError("Compare pulses in context or summary over at most 30 s with tolerance 20, 40 or 80 ms.")
    if window_seconds is not None and (view == "legacy" or not 0 < window_seconds <= 120):
        raise ValueError("Use window_seconds in (0, 120] with context or summary.")
    if picture is not None:
        from clipflow.music.placement import PictureTiming

        if window_seconds is None:
            raise ValueError("Supply window_seconds for the selected picture duration.")
        picture = PictureTiming.model_validate(picture)
        picture.playback(window_seconds)
    if view == "legacy":
        if music_interpretation_path is not None:
            raise ValueError("Use a music interpretation with context or summary.")
        return _events(_decode(ws.audio(audio), start, end - start), start, adaptive=adaptive)
    if view not in ("context", "summary"):
        raise ValueError("Choose legacy, context or summary.")
    from clipflow.music.cues import context_bounds, describe_context, pulse_evidence, select_context

    source = ws.audio(audio)
    vocals = (_vocal_intervals(ws, source, music_interpretation_path, start, end)
              if music_interpretation_path is not None else [])
    first, stop = context_bounds(start, end, RATE)
    pcm = _decode(source, first / RATE, (stop - first) / RATE)
    raw = _events(pcm, 0, adaptive=adaptive, all_drops=True)
    result = select_context(raw, pcm, first, RATE, start, end)
    if pulse_tolerance_ms is not None:
        song = song_reader(audio, start, end)
        pulse = pulse_evidence(result["attacks"], song, pulse_tolerance_ms)
        if view == "summary" and result["attacks"]:
            strongest = max(result["attacks"], key=lambda a: a["rise"])["at"]
            pulse["rows"] = [row for row in pulse["rows"] if row[0] == strongest]
        result["pulse"] = pulse
    return describe_context(result, pcm, first, RATE, raw["gate"], compact=view == "summary",
                            window_seconds=window_seconds, vocals=vocals, picture=picture)


def _local_library(ws, folders):
    cfg = SFXRegistry(ws).select("local")
    return LocalSFX(ws, (cfg.folders or ["sfxs"]) if folders is None else folders)


def index_sfx(ws, folders, action):
    """Manage background indexing for explicitly selected or configured folders."""
    from clipflow.application.editing.sound_search import ClapBackend, service

    local = _local_library(ws, folders)
    return service(ws).control(local, ClapBackend(ws), action)


def resume_sfx(ws):
    """Recheck provider configuration and bindings before restarting an interrupted job."""
    from clipflow.application.editing.sound_search import ClapBackend, service

    service(ws).resume(lambda folders: (_local_library(ws, folders), ClapBackend(ws)))


def rank_sfx(ws, query, folders, limit=5, refresh=False, tags=None):
    """Rank local audio with optional exact tag filters and credit sheet evidence."""
    from clipflow.application.editing.sfx_metadata import normalize
    from clipflow.application.editing.sound_search import search_index

    local = _local_library(ws, folders)
    if not re.search(r"[^\W_]", query) or not 1 <= limit <= 10:
        raise ValueError("Use a query and a limit of 1–10.")
    if tags:
        if not isinstance(tags, list) or any(not isinstance(t, str) or not normalize(t) for t in tags):
            raise ValueError("Use non-empty tag names.")
        return search_index(local, query, limit, refresh, tags)
    return search_index(local, query, limit, refresh)


def _motion(samples, mouth, adaptive=False):
    import cv2

    rows = []
    previous = velocity = None
    prior = 0.0
    for at, image in samples:
        if previous is not None:
            dt = at - prior
            h, w = image.shape
            (dx, dy), quality = cv2.phaseCorrelate(previous.copy(), image.copy())
            if not all(map(math.isfinite, (dx, dy, quality))) or quality < 0.15:
                dx = dy = 0
                quality = 0
            aligned = cv2.warpAffine(
                previous,
                np.float32([[1, 0, round(dx)], [0, 1, round(dy)]]),
                (w, h),
                borderMode=cv2.BORDER_REFLECT,
            )
            residual = abs(image - aligned)
            error = float(residual.mean())
            uncertain = not quality or error > 32
            v = np.array([dx, dy]) / dt
            accel = (
                float(np.linalg.norm(v - velocity) / dt) if velocity is not None and not uncertain else None
            )
            row = dict(
                at=at,
                dx_px=dx,
                dy_px=dy,
                translation_response=quality,
                mae=error,
                acceleration_px_s2=accel,
                interpolation_review=bool(uncertain or math.hypot(dx, dy) > w / 10),
            )
            if adaptive:
                row.update(registered=not uncertain, speed_px_s=float(np.linalg.norm(v)), step_s=dt)
            if mouth:
                x, y, r, b = mouth
                area = np.s_[int(y * h) : int(b * h), int(x * w) : int(r * w)]
                if not residual[area].size:
                    raise ValueError("Mouth box too small.")
                raw = float(abs(image - previous)[area].mean())
                local = float(residual[area].mean())
                if adaptive:
                    row["surround_mae"] = surrounding_error(residual, area)
                row.update(
                    raw_mouth_mae=raw,
                    mouth_mae=local,
                    mouth_activity=None if uncertain else local > max(10, error * 2),
                )
            rows.append(row)
            velocity = None if uncertain else v
        previous, prior = image, at
    if not rows:
        raise ValueError("Expected at least two frames.")
    if adaptive:
        review_registration(rows)
        review_activity(rows)
    peak = max(
        (r for r in rows if r["acceleration_px_s2"]), key=lambda r: r["acceleration_px_s2"], default=None
    )
    return dict(
        frames=rows,
        contact_review_at=peak["at"] if peak else None,
        note="Peak global acceleration only. Check cuts, contact and speech visually. Motion in proxy pixels.",
    )


def shot_cues(ws, video, start, end, mouth=None, adaptive=False):
    """Estimate scene translation and residual motion in an optional normalized mouth rectangle."""
    if not 0 <= start < end or end - start > 10:
        raise ValueError("Use a range of at most 10 seconds.")
    if mouth is not None and not (
        len(mouth) == 4 and 0 <= mouth[0] < mouth[2] <= 1 and 0 <= mouth[1] < mouth[3] <= 1
    ):
        raise ValueError("Supply normalized left, top, right, bottom.")
    name = str(ws.video(video, allow_generated=True))
    clock = SourceVideoClock.from_source(name)

    def samples():
        for item in decode_frames(name, start, end, clock):
            if start <= item.timestamp < end:
                f = item.frame
                w = min(f.width, 384)
                yield (
                    item.timestamp,
                    f.reformat(width=w, height=max(1, round(w * f.height / f.width)), format="gray")
                    .to_ndarray()
                    .astype("float32"),
                )

    return _motion(samples(), mouth, adaptive)
