"""Place separated source effects under a finished song as a quiet bed."""
from typing import List, Optional

import numpy as np
from scipy.ndimage import minimum_filter1d

QUIET_PEAK_DB = -35.0  # a clip whose loud effects frames stay under this is skipped
TARGET_PEAK_DB = -20.0  # the median kept clip's effects peak after the one shared gain
BELOW_SONG_DB = 4.0  # effects never come closer than this to the song at any moment


def effects_peak_db(piece: np.ndarray, hop: int = 1024) -> float:
    """95th-percentile frame level of a mono or stereo piece, in dBFS."""
    mono = piece.mean(axis=1) if piece.ndim == 2 else piece
    if len(mono) < hop * 4:
        return -120.0
    frames = np.sqrt(np.mean(mono[: len(mono) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    return float(np.percentile(20 * np.log10(frames + 1e-9), 95))


def _level(audio: np.ndarray, window: int) -> np.ndarray:
    return np.sqrt(np.convolve((audio**2).mean(axis=1), np.ones(window) / window, mode="same")) + 1e-9


def build_bed(song: np.ndarray, pieces: List[Optional[np.ndarray]], starts: List[float], sr: int) -> np.ndarray:
    """Return a stereo bed the length of ``song``: kept pieces at one gain, capped under the song.

    :param song: Rendered song audio, ``(samples, 2)``.
    :param pieces: Per clip, its stereo effects audio or None; quiet pieces are skipped.
    :param starts: Per clip, its start on the song's timeline in seconds.
    """
    peaks = [effects_peak_db(p) if p is not None else -120.0 for p in pieces]
    kept = [i for i, peak in enumerate(peaks) if peak >= QUIET_PEAK_DB]
    bed = np.zeros_like(song)
    if not kept:
        return bed
    # One gain for every clip keeps a punch louder than footsteps, as in the source.
    gain = 10 ** ((TARGET_PEAK_DB - float(np.median([peaks[i] for i in kept]))) / 20)
    for i in kept:
        piece = pieces[i] * gain
        fade = min(int(0.015 * sr), len(piece) // 4)
        if fade:
            ramp = np.linspace(0, 1, fade)[:, None]
            piece[:fade] *= ramp
            piece[len(piece) - fade :] *= ramp[::-1]
        t = max(0, int(round(starts[i] * sr)))
        end = min(len(bed), t + len(piece))
        if end > t:
            bed[t:end] += piece[: end - t]
    # Live 000d: louder beds buried the song ("надто гучно"); 016a on the loud GLITCH: effects were barely heard
    # 14 dB under, and the user chose +10 dB. The music still leads.
    window = max(1, int(0.2 * sr))
    cap = np.minimum(1.0, _level(song, window) * 10 ** (-BELOW_SONG_DB / 20) / _level(bed, window))
    # Smooth only after a wide minimum: at a sudden music drop the loud side's cap must not leak over.
    cap = minimum_filter1d(cap, size=2 * window + 1, mode="nearest")
    return bed * np.convolve(cap, np.ones(window) / window, mode="same")[:, None]
