"""Rank local evidence for editorial review without changing a cut."""

import math
import re
import subprocess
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


def _events(pcm, start, persistence=True, adaptive=False, *, gate_only=False):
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
        drops=drops[:10],
        attacks=attacks,
        pauses=pauses,
        decoded_end=start + len(frames) / 50,
        note="20 ms energy candidates. Relative strength is not a probability. Verify against look_song.",
    )


def music_cues(ws, audio, start, end, adaptive=False):
    """Return candidate changes on the song clock."""
    if not 0 <= start < end or end - start > 120:
        raise ValueError("Use a range of at most 120 seconds.")
    return _events(_decode(ws.audio(audio), start, end - start), start, adaptive=adaptive)


_GROUPS = [
    ("удар", "impact", "hit", "slam", "punch", "boom", "thud"),
    ("свист", "проліт", "whoosh", "whip", "flyby", "swoosh", "swish"),
    ("грім", "thunder", "rumble"),
    ("підйом", "riser", "rise", "build"),
    ("вибух", "explosion", "blast"),
    ("крок", "footstep", "step"),
]
_LOW = {"низький", "бас", "deep", "low", "bass", "heavy"}
_HIGH = {"високий", "bright", "sharp", "high"}


def rank_sfx(ws, query, folders, limit=5, spectral=True, method="auto"):
    """Prefer audio embeddings when installed, keeping offline lexical compatibility."""
    from clipflow.application.editing.sound_search import model_directory, semantic_search

    cfg = SFXRegistry(ws).select("local")
    local = LocalSFX(ws, (cfg.folders or ["sfxs"]) if folders is None else folders)
    tokens = set(re.findall(r"[^\W_]+", query.casefold()))
    if not tokens or not 1 <= limit <= 10:
        raise ValueError("Use a query and a limit of 1–10.")
    if method not in {"auto", "legacy", "semantic", "hybrid"}:
        raise ValueError("Use auto, legacy, semantic or hybrid.")
    rows = local.candidates()
    more = False
    if method == "hybrid":
        report = semantic_search(ws, query, rows, more, 10)
        terms = {word for word in tokens if len(word) >= 3}
        for row in report["results"]:
            words = set(re.findall(r"[^\W_]+", row["title"].casefold()))
            row["title_hits"] = len(terms & words)
        ranked = sorted(report["results"], key=lambda row: -row["title_hits"])
        return dict(report, method="hybrid", results=ranked[:limit])
    if method == "semantic" or (method == "auto" and model_directory(ws).is_dir()):
        if method == "auto":
            for row in rows:
                row["filename_match"] = tokens.issubset(re.findall(r"[^\W_]+", row["title"].casefold()))
        return semantic_search(ws, query, rows, more, limit)
    terms = sorted(tokens - _LOW - _HIGH)
    groups = [next((g for g in _GROUPS if term in g), (term,)) for term in terms]
    candidates = []
    for row in rows:
        words = set(re.findall(r"[^\W_]+", row["path"].casefold()))
        if all(words.intersection(group) for group in groups):
            candidates.append(dict(**row, score=len(words.intersection(terms))))
    candidates.sort(key=lambda r: -r["score"])
    pool, skipped = [], []
    for row in candidates[:24]:
        if spectral:
            path = ws.sound_effect(row["path"])
            try:
                x = _decode(path, 0, 2)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
                skipped.append(dict(path=row["path"], reason=type(exc).__name__))
                continue
            low, high = _bands(x)
            row.update(bass=low, treble=high, peak_s=int(abs(x).max(axis=1).argmax()) / RATE)
            row["score"] += (low if tokens & _LOW else 0) + (high if tokens & _HIGH else 0)
        pool.append(row)
    pool.sort(key=lambda r: -r["score"])
    return dict(
        results=pool[:limit],
        **({"skipped": skipped} if skipped else {}),
        matched=len(candidates),
        truncated=more or len(candidates) > 24,
        method="Local synonym groups and optional stereo band fractions, first two seconds.",
    )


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
