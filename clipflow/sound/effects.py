"""Ten fast sound effects for scripts that build their own soundtrack.

Every function returns new 48 kHz stereo samples as float32 of shape (frames, 2) with a peak of 0.5, so calls can be
layered in any order. Lengths and times are seconds, pitches are Hz. The same `seed` repeats the same sound, another
one gives a variation.
"""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np

from clipflow.sound.audio import RATE, decode_excerpt, wav_bytes

_PEAK = 0.5
_WINDOW = 1024


def _clock(seconds: float) -> np.ndarray:
    """Return the time of every sample in seconds."""
    if not 0.01 <= seconds <= 60:
        raise ValueError("Use a length from 0.01 to 60 seconds.")
    return np.arange(round(seconds * RATE), dtype=np.float32) / RATE


def _finish(sound: np.ndarray, attack: float = 0.001, release: float = 0.01) -> np.ndarray:
    """Return stereo samples without clicks at the ends, scaled to the shared peak."""
    sound = np.array(sound if sound.ndim == 2 else np.stack((sound, sound), 1), np.float32)
    for edge, seconds in ((sound, attack), (sound[::-1], release)):
        count = min(len(sound), max(1, round(seconds * RATE)))
        edge[:count] *= np.linspace(0, 1, count, dtype=np.float32)[:, None]
    peak = float(np.abs(sound).max())
    if not np.isfinite(peak):
        raise ValueError("The settings give invalid samples.")
    return sound * (_PEAK / peak) if peak > 1e-9 else sound


def _noise(rng: np.random.Generator, frames: int, gain: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Filter stereo noise with a response that changes over time.

    Args:
        gain: Return linear gains for frequencies of shape (1, bins) at times of shape (steps, 1).
    """
    hop = _WINDOW // 2
    steps = frames // hop + 2
    raw = rng.standard_normal((2, (steps + 1) * hop), dtype=np.float32)
    window = np.sin(np.pi * (np.arange(_WINDOW, dtype=np.float32) + 0.5) / _WINDOW)
    blocks = np.lib.stride_tricks.sliding_window_view(raw, _WINDOW, axis=1)[:, ::hop] * window
    freqs = np.arange(_WINDOW // 2 + 1, dtype=np.float32)[None] * (RATE / _WINDOW)
    times = np.arange(steps, dtype=np.float32)[:, None] * (hop / RATE)
    shaped = np.fft.irfft(np.fft.rfft(blocks) * gain(np.maximum(freqs, 1), times).astype(np.float32), _WINDOW).astype(np.float32) * window
    result = np.zeros_like(raw)
    # Half-overlapping blocks never share samples with the block after next.
    for first in (0, 1):
        part = shaped[:, first::2].reshape(2, -1)
        result[:, first * hop:first * hop + part.shape[1]] += part
    return result[:, hop:hop + frames].T


def _band(freqs: np.ndarray, center: float | np.ndarray, octaves: float) -> np.ndarray:
    """Pass a bell-shaped band around `center`, measured in octaves."""
    return np.exp(-0.5 * (np.log2(freqs / center) / octaves) ** 2)


def _tone(pitch: np.ndarray, phase: float = 0.0) -> np.ndarray:
    """Play a sine whose pitch in Hz changes on every sample."""
    turns = np.cumsum(pitch, dtype=np.float64) / RATE + phase
    # Whole turns are dropped first, so the sine itself can run in the faster float32.
    return np.sin((turns - np.floor(turns)).astype(np.float32) * np.float32(2 * np.pi))


@lru_cache(maxsize=4)
def _hall(seconds: float) -> np.ndarray:
    """Make a dense stereo echo that loses its highs as it dies out."""
    frames = round(seconds * RATE)
    echo = _noise(np.random.default_rng(11), frames, lambda f, t: np.exp(-t * (6.9 / seconds) * (0.6 + (f / 5000))))
    echo[:480] *= np.linspace(0, 1, 480, dtype=np.float32)[:, None]
    return echo / np.sqrt((echo**2).sum(axis=0))


def _room(sound: np.ndarray, amount: float, seconds: float = 1.2) -> np.ndarray:
    """Add an echo without changing the length."""
    if not amount:
        return sound
    from scipy.signal import oaconvolve  # Takes a moment to import, and most scripts never need it.

    wet = oaconvolve(sound, _hall(seconds), axes=0)[:len(sound)].astype(np.float32)
    return sound + wet * (amount * float(np.abs(sound).max()) / max(float(np.abs(wet).max()), 1e-9))


def load(path: str | Path, offset: float = 0.0, seconds: float = 10.0) -> np.ndarray:
    """Read part of a recording as samples for `layer`, `reverse` or `glitch`."""
    return np.array(decode_excerpt(Path(path), offset, seconds), np.float32)


def layer(*parts: np.ndarray | tuple[np.ndarray, float, float]) -> np.ndarray:
    """Play sounds together. Each part is a sound or `(sound, start_seconds, gain_db)`."""
    rows = [part if isinstance(part, tuple) else (part, 0.0, 0.0) for part in parts]
    if not rows or any(start < 0 for _, start, _ in rows):
        raise ValueError("Supply at least one sound, starting at 0 or later.")
    placed = [(sound, round(start * RATE), 10 ** (gain / 20)) for sound, start, gain in rows]
    result = np.zeros((max(start + len(sound) for sound, start, _ in placed), 2), np.float32)
    for sound, start, gain in placed:
        result[start:start + len(sound)] += sound * np.float32(gain)
    return _finish(result, 0, 0)  # Fading again would soften the front of a hit.


def save(path: str | Path, sound: np.ndarray, peak_db: float = -3.0) -> Path:
    """Write a new 48 kHz WAV with this peak.

    Raises:
        FileExistsError: If the file exists.
    """
    if peak_db > 0 or not (peak := float(np.abs(sound).max())):
        raise ValueError("Expected an audible sound and a peak of 0 dB or less.")
    pcm = np.rint(sound / peak * 10 ** (peak_db / 20) * 32767).astype(np.int16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(wav_bytes(pcm))
    return path


def whoosh(seconds: float = 0.7, peak: float = 0.55, low: float = 250.0, high: float = 4500.0,
           pan: float = 0.6, seed: int = 0) -> np.ndarray:
    """Rush of air for a fast move, a whip pan or a transition.

    Args:
        peak: Moment of the loudest point, as a share of the length.
        pan: Travel across the stereo picture, from -1 (right to left) to 1 (left to right).
    """
    time = _clock(seconds)
    top = max(seconds * peak, 0.01)

    def near(t):
        # Air swells before the object passes and falls off quicker.
        return np.where(t < top, np.exp(-3.5 * (1 - t / top)), np.exp(-5 * (t - top) / max(seconds - top, 0.01)))

    def gain(f, t):
        center = low * (high / low) ** near(t)
        return near(t) * (_band(f, center, 0.9) + 0.5 * _band(f, center / 3, 0.7)) / np.sqrt(f / 500)

    air = _noise(np.random.default_rng(seed), len(time), gain)
    side = (0.5 + 0.5 * pan * np.tanh((time / seconds - peak) * 5)) * (np.pi / 2)
    return _finish(air * np.stack((np.cos(side), np.sin(side)), 1), 0.01, 0.03)


def impact(seconds: float = 1.6, weight: float = 0.6, crack: float = 0.5, room: float = 0.4,
           seed: int = 0) -> np.ndarray:
    """Hit with a low thump, a struck body and a sharp front.

    Args:
        weight: Strength of the low thump.
        crack: Strength of the sharp front.
        room: Strength of the echo.
    """
    time, rng = _clock(seconds), np.random.default_rng(seed)
    thump = _tone(48 + 130 * np.exp(-time / 0.03)) * np.exp(-time / 0.22)
    body = sum(_tone(np.full_like(time, pitch), rng.random()) * np.exp(-time * pitch / 25) * 170 / pitch
               for pitch in 170 * np.array([1, 1.59, 2.14, 2.65, 3.5]) * rng.uniform(0.94, 1.06, 5))
    front = _noise(rng, len(time), lambda f, t: np.exp(-t / (0.012 + 20 / (f + 200))) * np.sqrt(f / (f + 300)))
    front /= np.abs(front).max()
    # Saturation spreads the thump into overtones that small speakers can play.
    mono = np.tanh(3 * (weight * thump + 0.35 * body))
    return _finish(_room(mono[:, None] + 1.6 * crack * front, room), 0.0002, seconds * 0.25)


def sub_drop(seconds: float = 1.8, start: float = 95.0, end: float = 28.0, drive: float = 1.5) -> np.ndarray:
    """Falling bass under a hit or a slow-motion moment. `drive` adds overtones that small speakers can play."""
    time = _clock(seconds)
    pitch = end + (start - end) * np.exp(-3.5 * time / seconds)
    level = np.minimum(1, time / 0.008) * np.exp(-2.2 * time / seconds)
    return _finish(np.tanh((1 + 2 * drive) * _tone(pitch) * level) + 0.4 * drive * _tone(2 * pitch) * level**2,
                   0.002, seconds * 0.35)


def riser(seconds: float = 2.5, low: float = 180.0, high: float = 6000.0, tone: float = 0.35,
          seed: int = 0) -> np.ndarray:
    """Growing tension that stops dead at its end, so end it on the cut. `tone` mixes in a climbing chord."""
    time, rng = _clock(seconds), np.random.default_rng(seed)
    part = time / seconds
    air = _noise(rng, len(time), lambda f, t: _band(f, low * (high / low) ** np.minimum(t / seconds, 1), 0.9)
                 * np.minimum(t / seconds, 1) ** 1.6 / np.sqrt(f / 500))
    air /= np.abs(air).max()
    pulse = 1 - 0.45 * part * (0.5 + 0.5 * _tone(3 + 15 * part**2))
    # Slightly different voices on each side widen the chord.
    chord = np.stack([sum(_tone(pitch * 2 ** (part + rng.normal(0, 0.004)), rng.random()) / n
                          for n, pitch in enumerate((220, 220.9, 329.6, 440), 1)) for _ in range(2)], 1)
    return _finish((air + tone * chord * part[:, None] ** 2 / 2) * pulse[:, None], 0.02, 0.004)


def reverse(sound: np.ndarray, room: float = 0.6, seconds: float | None = None) -> np.ndarray:
    """Turn any sound around so that it swells into its hit. End it on the cut.

    Args:
        room: Strength of the echo, which becomes the swell.
        seconds: New length. Without it the length stays.
    """
    if seconds is not None:
        frames = len(_clock(seconds))
        sound = np.pad(sound[:frames], ((0, max(0, frames - len(sound))), (0, 0)))
    return _finish(_room(sound, room, 2.0)[::-1], 0.02, 0.003)


def click(seconds: float = 0.09, pitch: float = 2200.0, double: float = 0.0, seed: int = 0) -> np.ndarray:
    """Short mechanical tick for text, buttons and counters.

    Args:
        double: Delay of a second, softer tick. About 0.05 sounds like a camera shutter.
    """
    time, rng = _clock(seconds), np.random.default_rng(seed)

    def tick(delay, scale):
        since = np.maximum(time - delay, 0)
        ring = sum(_tone(np.full_like(time, scale * pitch * ratio), rng.random()) * np.exp(-since * scale * pitch * ratio / 9)
                   for ratio in (1, 1.83, 2.71))
        snap = rng.standard_normal((len(time), 2), dtype=np.float32) * np.exp(-since / 0.0012)[:, None]
        return (ring[:, None] / 3 + 0.8 * snap) * (time >= delay)[:, None]

    sound = tick(0.0, 1.0)
    if double:
        sound = sound + 0.7 * tick(double, 0.72)
    return _finish(sound, 0.0002, 0.004)


def glitch(sound: np.ndarray | None = None, seconds: float = 0.5, pieces: int = 10, crush: float = 0.5,
           seed: int = 0) -> np.ndarray:
    """Stutter, drop out and distort a recording, or a digital buzz when `sound` is omitted.

    Args:
        pieces: Number of slices. Each one repeats a tiny part of the sound.
        crush: Loss of sample rate and bits, from 0 to 1.
    """
    time, rng = _clock(seconds), np.random.default_rng(seed)
    if sound is None:
        steps = rng.choice([110, 220, 440, 880, 1760, 3520], 24).astype(np.float32)
        pitch = steps[np.minimum((time / seconds * 24).astype(int), 23)]
        buzz = np.sign(_tone(pitch)) * 0.5 + 0.5 * rng.standard_normal(len(time), dtype=np.float32)
        sound = np.stack((buzz, buzz), 1)
    result: np.ndarray = np.zeros((len(time), 2), np.float32)
    # Slices start on a 5 ms grid.
    grid = np.arange(240, len(time), 240)
    cuts = rng.choice(grid, min(max(0, pieces - 1), len(grid)), replace=False)
    edges = np.r_[0, np.sort(cuts), len(time)].astype(int)
    for first, last in zip(edges, edges[1:]):
        if rng.random() < 0.2:
            continue  # A gap between bursts.
        grain = int(rng.integers(240, 2400))
        origin = int(rng.integers(0, max(1, len(sound) - grain)))
        held = 1 + int(rng.random() * 14 * crush)
        spot = origin + (np.arange(last - first) % grain) // held * held
        slice_ = sound[np.minimum(spot, len(sound) - 1)]
        balance = rng.uniform(0.35, 1, 2)
        result[first:last] = slice_ / max(float(np.abs(slice_).max()), 1e-6) * balance
    if crush:
        levels = 2 ** (10 - 7 * crush)
        result = np.rint(result * levels) / levels
    return _finish(result, 0.0005, 0.002)


def static(seconds: float = 1.0, crackle: float = 0.4, hum: float = 0.2, flicker: float = 0.5,
           seed: int = 0) -> np.ndarray:
    """Hiss, crackle and mains hum for film grain, tape and broken signals.

    Args:
        flicker: How much the hiss jumps in level, from 0 to 1.
    """
    from scipy.signal import oaconvolve

    time, rng = _clock(seconds), np.random.default_rng(seed)
    hiss = _noise(rng, len(time), lambda f, t: np.sqrt(300 / (f + 300)) * (f > 80))
    hiss /= np.abs(hiss).max()
    jumps = rng.uniform(1 - flicker, 1, max(2, round(seconds * 24)) + 1)
    sound = hiss * np.interp(time, np.linspace(0, seconds, len(jumps)), jumps).astype(np.float32)[:, None]
    pops = np.zeros((len(time), 2), np.float32)
    count = rng.poisson(40 * seconds * crackle)
    pops[rng.integers(0, len(time), count)] = rng.normal(0, 1, (count, 1)) * rng.uniform(0.3, 1, (count, 2))
    decay = np.exp(-np.arange(96) / 12) * np.cos(np.arange(96) * 0.6)
    sound += 1.5 * crackle * oaconvolve(pops, decay[:, None], axes=0)[:len(time)]
    mains = np.sum([_tone(np.full_like(time, 50 * n)) / n for n in (1, 2, 3, 5)], axis=0)
    return _finish(sound + hum * mains[:, None] / 2, 0.005, 0.005)


def shimmer(seconds: float = 1.8, pitch: float = 1500.0, density: float = 18.0, room: float = 0.5,
            seed: int = 0) -> np.ndarray:
    """Cloud of small bells for light, magic, memories and particles. `density` is bells per second."""
    time, rng = _clock(seconds), np.random.default_rng(seed)
    result = np.zeros((len(time), 2), np.float32)
    count = max(1, round(density * seconds * 0.7))
    # A pentatonic scale never clashes with itself.
    notes = pitch * 2 ** (rng.choice([0, 2, 4, 7, 9, 12, 14, 16, 19], count) / 12)
    for note, start in zip(notes.tolist(), rng.uniform(0, 0.7, count) * seconds):
        first = int(start * RATE)
        since = time[:min(len(time) - first, round(0.9 * RATE))]
        bell = sum(np.sin(2 * np.pi * note * ratio * since) * np.exp(-since * rate) * level
                   for ratio, rate, level in ((1, 6, 1), (2.76, 11, 0.35), (5.4, 22, 0.12)) if note * ratio < 20000)
        side = rng.uniform(0.1, 0.9) * np.pi / 2
        volume = rng.uniform(0.3, 1) * np.minimum(1, since / 0.003)
        result[first:first + len(since)] += (bell * volume)[:, None] * np.array([np.cos(side), np.sin(side)], np.float32)
    return _finish(_room(result, room, 1.6), 0.002, seconds * 0.25)


def rumble(seconds: float = 3.0, pitch: float = 55.0, motion: float = 0.5, seed: int = 0) -> np.ndarray:
    """Low, uneven roar for danger, engines, earthquakes and distant weight. `motion` is how much it heaves."""
    time, rng = _clock(seconds), np.random.default_rng(seed)
    roar = _noise(rng, len(time), lambda f, t: _band(f, pitch, 0.7) + 0.12 * _band(f, pitch * 4, 0.8))
    heave = rng.uniform(1 - motion, 1, max(2, round(seconds * 3)) + 1)
    level = np.interp(time, np.linspace(0, seconds, len(heave)), heave).astype(np.float32)
    # Saturation adds overtones that small speakers can play.
    roar = np.tanh(roar * level[:, None] * (1.8 / float(np.abs(roar).max())))
    return _finish(roar, seconds * 0.15, seconds * 0.25)


# Tests, the benchmark and the index read this table.
EXAMPLES = {
    "whoosh": whoosh,
    "impact": impact,
    "sub_drop": sub_drop,
    "riser": riser,
    "reverse": lambda: reverse(impact(), seconds=1.5),
    "click": lambda: click(double=0.05, seconds=0.15),
    "glitch": glitch,
    "static": static,
    "shimmer": shimmer,
    "rumble": rumble,
}
