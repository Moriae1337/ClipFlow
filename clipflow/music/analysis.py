"""Analyze track energy, beats, candidate edit windows, and structural sections."""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Tuple, cast

import numpy as np
from numpy.typing import ArrayLike

from clipflow.contracts.music import BeatPoint, MusicAnalysis, MusicSection
from clipflow.music.constants import (
    ANALYSIS_HOP_LENGTH,
    BASS_ACCENT_WEIGHT,
    BASS_MAX_HZ,
    BASS_MEL_BANDS,
    BASS_MIN_HZ,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WINDOW_SECONDS,
    DOWNBEAT_ACCENT_THRESHOLD,
    FALLBACK_BPM,
    MACRO_SECTION_SECONDS,
    MACRO_TAIL_TOLERANCE,
    MAX_MACRO_SECTIONS,
    MIN_MACRO_AUDIO_SECONDS,
    MIN_MACRO_DURATION,
    ONSET_ACCENT_WEIGHT,
)
from clipflow.music.models import ActivitySample, MusicActivity, PreparedMusic
from clipflow.tracing import traced

try:
    import librosa
except Exception:
    librosa = None


def select_edit_window(
    onset_env: np.ndarray,
    duration: float,
    target_window: float,
    sr: int,
    hop_length: int = ANALYSIS_HOP_LENGTH,
) -> Tuple[float, float]:
    """Choose a measured energy window without assuming a narrative arc."""
    if duration <= target_window:
        return 0.0, duration

    frames_per_sec = float(sr) / float(hop_length)
    window_frames = int(target_window * frames_per_sec)

    if window_frames >= len(onset_env):
        return 0.0, duration

    kernel = np.ones(window_frames) / float(window_frames)
    smoothed_energy = np.convolve(onset_env, kernel, mode="valid")

    best_frame_idx = int(np.argmax(smoothed_energy))

    best_start = float(best_frame_idx / frames_per_sec)
    best_end = min(duration, best_start + target_window)

    if best_end - best_start < target_window and best_start > 0:
        best_start = max(0.0, best_end - target_window)

    return float(best_start), float(best_end)


def _bass_envelope(y: np.ndarray, sr: int, *, librosa_module: Any = None) -> np.ndarray:
    """Measure low-frequency energy for both beats and macro sections."""
    lib = librosa_module if librosa_module is not None else librosa
    if lib is None:
        import librosa as lib
    spectrum = lib.feature.melspectrogram(
        y=y, sr=sr, fmin=BASS_MIN_HZ, fmax=BASS_MAX_HZ, n_mels=BASS_MEL_BANDS
    )
    return np.mean(spectrum, axis=0)


def _macro_sections(bound_times: List[float], norm_e: List[float]) -> List[MusicSection]:
    """Assign structural labels to normalized segment energies."""
    return [
        MusicSection(
            start=round(float(a), 2),
            end=round(float(b), 2),
            label="acoustic_section",
            energy_level="unknown",
            mean_energy=float(energy),
        )
        for a, b, energy in zip(bound_times, bound_times[1:], norm_e)
    ]


def extract_track_macro_sections(
    y: np.ndarray,
    sr: int,
    duration: float,
    rms: Optional[np.ndarray] = None,
    bass_env: Optional[np.ndarray] = None,
    *,
    librosa_module: Any = None,
) -> List[MusicSection]:
    """Extract structural sections across the full track.

    :param duration: Track duration in seconds.
    :param rms: Optional frame energy aligned with ``bass_env`` on the analysis hop.
    :returns: Neutral measured sections; missing structure remains empty.
    """
    if duration < MIN_MACRO_DURATION or len(y) < sr * MIN_MACRO_AUDIO_SECONDS:
        return []

    try:
        lib = librosa_module if librosa_module is not None else librosa
        if lib is None:
            import librosa as lib

        if rms is None:
            rms = lib.feature.rms(y=y)[0]
        if bass_env is None:
            bass_env = _bass_envelope(y, sr, librosa_module=lib)

        chroma = lib.feature.chroma_stft(y=y, sr=sr)
        mfcc = lib.feature.mfcc(y=y, sr=sr, n_mfcc=12)
        n_frames = chroma.shape[1]
        rms_res = rms[:n_frames] if len(rms) >= n_frames else np.pad(rms, (0, n_frames - len(rms)))
        features = np.vstack([chroma, mfcc, rms_res])

        k = max(2, min(MAX_MACRO_SECTIONS, int(duration / MACRO_SECTION_SECONDS)))
        if features.shape[1] <= k:
            raise ValueError("Too few frames for clustering")

        bound_frames = lib.segment.agglomerative(features, k=k)
        bound_times = list(lib.frames_to_time(bound_frames, sr=sr))
        bound_times[0] = 0.0
        if bound_times[-1] < duration - MACRO_TAIL_TOLERANCE:
            bound_times.append(duration)
        else:
            bound_times[-1] = duration

        times = lib.times_like(rms, sr=sr)
        max_rms = float(np.max(rms)) if np.max(rms) > 0 else 1.0
        norm_rms = rms / max_rms
        max_bass = float(np.max(bass_env)) if np.max(bass_env) > 0 else 1.0
        norm_bass = bass_env / max_bass

        raw_energies = []
        for i in range(len(bound_times) - 1):
            t0, t1 = bound_times[i], bound_times[i + 1]
            mask = (times >= t0) & (times < t1)
            seg_rms = float(np.mean(norm_rms[mask])) if np.any(mask) else 0.0
            seg_bass = float(np.mean(norm_bass[mask])) if np.any(mask) else 0.0
            seg_energy = 0.5 * seg_rms + 0.5 * seg_bass
            raw_energies.append(seg_energy)

        min_e = min(raw_energies) if raw_energies else 0.0
        max_e = max(raw_energies) if raw_energies else 1.0
        range_e = max_e - min_e if max_e > min_e else 1.0
        norm_e = [(e - min_e) / range_e for e in raw_energies]

        return _macro_sections(bound_times, norm_e)
    except Exception:
        return []


def _beat_points(
    beat_times: np.ndarray,
    onset_env_norm: np.ndarray,
    bass_norm: np.ndarray,
    sr: int,
    *,
    librosa_module: Any = None,
) -> List[BeatPoint]:
    """Build beat strengths and 4/4 accents from aligned feature envelopes."""
    lib = librosa_module if librosa_module is not None else librosa
    if lib is None:
        import librosa as lib

    beats: List[BeatPoint] = []
    for idx, b_time in enumerate(beat_times):
        frame_idx = int(lib.time_to_frames(b_time, sr=sr))
        frame_idx = min(max(0, frame_idx), len(onset_env_norm) - 1)
        strength = float(onset_env_norm[frame_idx]) if frame_idx >= 0 else 0.5

        bass_idx = min(frame_idx, len(bass_norm) - 1)
        bass_strength = float(bass_norm[bass_idx]) if bass_idx >= 0 else 0.5
        accent_score = float(
            np.clip(ONSET_ACCENT_WEIGHT * strength + BASS_ACCENT_WEIGHT * bass_strength, 0.0, 1.0)
        )
        is_downbeat = bool(idx % 4 == 0 or (accent_score >= DOWNBEAT_ACCENT_THRESHOLD and idx % 2 == 0))

        beats.append(
            BeatPoint(
                time=float(b_time),
                strength=min(1.0, max(0.0, strength)),
                is_downbeat=is_downbeat,
                accent_score=accent_score,
            )
        )
    return beats


@traced("audio.analyze_music_with_activity")
def analyze_music_with_activity(
    file_path: str,
    target_window: float = DEFAULT_WINDOW_SECONDS,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> PreparedMusic:
    """Measure beats, attacks and raw acoustic evidence on the original music clock."""
    lib = librosa
    if lib is None:
        import librosa as lib

    y, loaded_sr = lib.load(file_path, sr=sr)
    # Librosa widens this return type even when an integer resampling rate was supplied.
    loaded_sr = cast(int, loaded_sr)
    duration = float(lib.get_duration(y=y, sr=loaded_sr))

    tempo, beat_frames = lib.beat.beat_track(y=y, sr=loaded_sr)
    bpm = float(np.atleast_1d(tempo)[0])

    if bpm <= 0:
        bpm = FALLBACK_BPM

    beat_times = lib.frames_to_time(beat_frames, sr=loaded_sr)
    onset_env = lib.onset.onset_strength(y=y, sr=loaded_sr)
    gap = float(np.max(np.diff(np.r_[0.0, beat_times, duration])))
    if gap > 3 * 60 / bpm:
        # The tracker's internal median-band onset can lose clipped/dense audio.
        # Retry with measured mean-band evidence, never a synthetic BPM grid.
        alt_tempo, alt_frames = lib.beat.beat_track(onset_envelope=onset_env, sr=loaded_sr)
        alt_times = lib.frames_to_time(alt_frames, sr=loaded_sr)
        alt_bpm = float(np.atleast_1d(alt_tempo)[0])
        alt_gap = float(np.max(np.diff(np.r_[0.0, alt_times, duration])))
        if len(alt_times) > len(beat_times) and alt_gap < gap and np.isfinite(alt_bpm) and alt_bpm > 0:
            bpm, beat_frames, beat_times = alt_bpm, alt_frames, alt_times

    rms = lib.feature.rms(y=y)[0]

    max_env = float(np.max(onset_env)) if len(onset_env) > 0 else 1.0
    onset_env_norm = onset_env / max_env if max_env > 0 else onset_env

    bass_available = True
    try:
        bass_env = _bass_envelope(y, loaded_sr, librosa_module=lib)
        max_bass = float(np.max(bass_env)) if len(bass_env) > 0 else 1.0
        bass_norm = bass_env / max_bass if max_bass > 0 else bass_env
    except Exception:
        bass_available = False
        bass_norm = onset_env_norm
        bass_env = onset_env

    beats = _beat_points(beat_times, onset_env_norm, bass_norm, loaded_sr, librosa_module=lib)

    onset_frames = lib.onset.onset_detect(onset_envelope=onset_env, sr=loaded_sr, units="frames")
    onsets = [
        BeatPoint(
            time=float(lib.frames_to_time(frame, sr=loaded_sr)),
            strength=float(min(1.0, max(0.0, onset_env_norm[min(int(frame), len(onset_env_norm) - 1)]))),
            accent_score=float(min(1.0, max(0.0, onset_env_norm[min(int(frame), len(onset_env_norm) - 1)]))),
        )
        for frame in onset_frames
    ]

    # Refine detected events against measured attack edges.
    for points in (beats, onsets):
        times = refine_attack_times(y, loaded_sr, [p.time for p in points])
        for point, time in zip(points, times):
            point.time = time

    # Extract macro structural sections for the whole track
    track_sections = extract_track_macro_sections(
        y=y, sr=loaded_sr, duration=duration, rms=rms, bass_env=bass_env, librosa_module=lib
    )
    best_start, best_end = select_edit_window(onset_env_norm, duration, target_window, loaded_sr)
    music = MusicAnalysis(
        file_path=file_path,
        duration=duration,
        bpm=bpm,
        beats=beats,
        onsets=onsets,
        best_start=best_start,
        best_end=min(best_end, duration),
        sections=track_sections,
    )
    activity = prepare_music_activity(
        rms,
        bass_env,
        onset_env,
        onset_frames,
        beat_frames,
        sr=loaded_sr,
        duration=duration,
        hop_length=ANALYSIS_HOP_LENGTH,
        bass_available=bass_available,
    )
    return PreparedMusic(music, activity)


def refine_attack_times(y: np.ndarray, sr: int, times: Iterable[float]) -> list[float]:
    """Move detections to supported rises within the preceding 80 ms.

    :returns: Source-clock seconds; unsupported detections retain their timestamps.
    """
    hop = max(1, round(sr * 0.002))
    count = len(y) // hop
    if count < 5:
        return [float(t) for t in times]
    envelope = np.sqrt(np.mean(np.square(y[: count * hop].reshape(count, hop)), axis=1))
    previous = np.convolve(envelope, np.ones(4) / 4, mode="full")[:count]
    baseline = np.r_[0, previous[:-1]]
    rises = envelope - baseline
    # A 2 ms window follows bass carrier phase; require longer energy growth first.
    energy = np.r_[0.0, np.cumsum(envelope**2, dtype=np.float64)]
    support = max(1, round(0.05 * sr / hop))
    minimum_support = max(1, round(0.02 * sr / hop))
    result = []
    for time in times:
        lo = max(4, support, int(np.ceil((time - 0.08) * sr / hop)))
        detection = min(count, int(time * sr / hop))
        hi = detection - minimum_support + 1
        if hi <= lo:
            result.append(float(time))
            continue
        indices = np.arange(lo, hi)
        before = (energy[indices] - energy[indices - support]) / support
        ends = np.minimum(indices + support, detection)
        after = (energy[ends] - energy[indices]) / (ends - indices)
        supported = after > before * 1.35
        if not np.any(supported):
            result.append(float(time))
            continue
        indices = indices[supported]
        index = int(indices[np.argmax(rises[indices])])
        local_level = float(np.max(envelope[lo:hi]))
        corrected = min(float(time), index * hop / sr)
        if rises[index] > max(1e-5, local_level * 0.2) and (not result or corrected >= result[-1]):
            result.append(corrected)
        else:
            result.append(float(time))
    return result


def prepare_music_activity(
    rms: ArrayLike,
    bass: ArrayLike,
    onset: ArrayLike,
    onset_frames: ArrayLike,
    beat_frames: ArrayLike,
    *,
    sr: int,
    duration: float,
    hop_length: int = 512,
    bass_available: bool = True,
) -> MusicActivity:
    """Aggregate aligned feature frames without inventing musical beats.

    :param bass: Mean mel-band power; RMS is amplitude, so their dB conversions differ.
    :returns: Full-track intervals in seconds, with missing evidence flagged explicitly.
    """
    if sr <= 0 or hop_length <= 0 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("Activity analysis requires positive sample rate, hop length and duration")
    features = [np.asarray(values, dtype=float).reshape(-1) for values in (rms, bass, onset)]
    count = min(map(len, features))
    reasons = []
    if not count:
        reasons.append("empty_features")
    if any(not np.all(np.isfinite(values)) for values in features):
        reasons.append("nonfinite_features")
    features = [np.nan_to_num(values[:count], nan=0, posinf=0, neginf=0) for values in features]
    if count * hop_length / sr + hop_length / sr < duration:
        reasons.append("incomplete_features")
    if not bass_available:
        reasons.append("bass_unavailable")
        features[1] = np.zeros(count)
    if not count or float(np.max(features[0])) <= 0.001:
        reasons.append("silent")
    beat_times = np.unique(np.asarray(beat_frames, dtype=float) * hop_length / sr)
    beat_times = beat_times[np.isfinite(beat_times) & (beat_times >= 0) & (beat_times <= duration)]
    if len(beat_times) < 2:
        reasons.append("insufficient_beats")
    boundaries = np.unique(np.r_[0, beat_times, duration])
    gaps: tuple[tuple[float, float], ...] = ()
    if len(beat_times) >= 2:
        maximum_gap = 3 * np.median(np.diff(beat_times))
        gaps = tuple((float(a), float(b)) for a, b in zip(boundaries, boundaries[1:]) if b - a > maximum_gap)
        if gaps:
            reasons.append("beat_gap")
    frame_times = np.arange(count) * hop_length / sr
    onset_times = np.asarray(onset_frames) * hop_length / sr
    samples = []
    for start, end in zip(boundaries, boundaries[1:]):
        mask = (frame_times >= start) & (frame_times < end)
        means = [float(np.mean(values[mask])) if np.any(mask) else 0 for values in features]
        if not np.any(mask):
            reasons.append("incomplete_features")
        samples.append(
            ActivitySample(
                float(start),
                float(end),
                float(20 * np.log10(max(means[0], 1e-9))),
                float(10 * np.log10(max(means[1], 1e-18))),
                means[2],
                int(np.count_nonzero((onset_times >= start) & (onset_times < end))),
            )
        )
    reason = ",".join(dict.fromkeys(reasons)) or "ok"
    return MusicActivity(tuple(samples), not reasons, reason, gaps)
