"""Measured acoustic segmentation and music-window selection without story presets."""

from typing import Any, List, Optional, Tuple

import librosa as _librosa
import numpy as np

from clipflow.contracts.music import MusicSection
from clipflow.music.constants import (
    ANALYSIS_HOP_LENGTH,
    BASS_MAX_HZ,
    BASS_MEL_BANDS,
    BASS_MIN_HZ,
    MACRO_SECTION_SECONDS,
    MACRO_TAIL_TOLERANCE,
    MAX_MACRO_SECTIONS,
    MIN_MACRO_AUDIO_SECONDS,
    MIN_MACRO_DURATION,
)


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
    lib = librosa_module if librosa_module is not None else _librosa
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
        lib = librosa_module if librosa_module is not None else _librosa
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
