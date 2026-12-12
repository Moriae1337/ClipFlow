"""Measure and fit dialogue loudness against the ducked music, without a model."""

import logging
import subprocess
from typing import Optional

import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.commands import VOICE_BAND_HZ, _build_audio_filtergraph

logger = logging.getLogger(__name__)

RATE = 44100
# 2 dB above the eval pass mark, so a line still clears it after the limiter.
TARGET_VOICE_OVER_MUSIC_DB = 8.0
# About +8.5 dB over the 0.75 base; more would lean on the limiter and distort.
MAX_VOICE_GAIN = 2.0


def _render_audio(plan: EditPlan) -> np.ndarray:
    """Mix the plan's audio exactly as the preview render does; returns mono samples."""
    inputs = ["-i", plan.music_path]
    for overlay in plan.dialogue_overlays:
        inputs += ["-i", overlay.asset_path]
    graph = "".join(_build_audio_filtergraph(plan, 0, 1))
    # Raw samples on stdout: soundfile and librosa hung inside the MCP server process.
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex", graph,
         "-map", "[outa]", "-ar", str(RATE), "-ac", "1", "-f", "f32le", "-"],
        check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=300,
    )
    return np.frombuffer(done.stdout, dtype="<f4").astype(np.float64)


def _rms_db(samples: np.ndarray) -> float:
    """Loudness of a sample span in dB full scale."""
    return float(20 * np.log10(np.sqrt(np.mean(samples ** 2)) + 1e-9)) if len(samples) else -180.0


# A frame this far under the line's loudest frame counts as the voice having stopped.
QUIET_BELOW_PEAK_DB = 30.0
TAIL_FRAME_SECONDS = 0.02


def audible_tail(path, start: float, end: float) -> float:
    """Seconds the voice keeps sounding after ``end`` before its first quiet frame.

    Loudness is relative to the line's loudest frame between ``start`` and ``end`` (stem seconds).
    :returns: 0 when no quiet frame follows, since then another line runs on without a pause.
    """
    try:
        done = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ar", str(RATE), "-ac", "1", "-f", "f32le", "-"],
            check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    samples = np.frombuffer(done.stdout, dtype="<f4").astype(np.float64)
    step = round(TAIL_FRAME_SECONDS * RATE)

    def frame(t):
        return _rms_db(samples[round(t * RATE):round(t * RATE) + step])

    levels = [frame(t) for t in np.arange(start, end, TAIL_FRAME_SECONDS)]
    if not levels:
        return 0.0
    peak, t = max(levels), end
    while round(t * RATE) + step <= len(samples):
        if frame(t) < peak - QUIET_BELOW_PEAK_DB:
            # Live 632845b9: "Це хто програв?" ended 0.18 s after the transcript's last word, mid-sound.
            return t - end
        t += TAIL_FRAME_SECONDS
    return 0.0


def _voice_band(samples: np.ndarray) -> np.ndarray:
    """Keep only the voice band of a sample span, where speech competes with the music."""
    spectrum = np.fft.rfft(samples)
    hz = np.fft.rfftfreq(len(samples), 1 / RATE)
    spectrum[(hz < VOICE_BAND_HZ[0]) | (hz > VOICE_BAND_HZ[1])] = 0
    return np.fft.irfft(spectrum, len(samples))


def measure_voice_levels(plan: EditPlan) -> Optional[list[dict]]:
    """Return voice and ducked-music dB under each overlay, or ``None`` when FFmpeg cannot mix.

    :returns: One ``dict(voice_db, music_db, voice_band_db, music_band_db)`` per overlay, in overlay
        order; the band values keep only 300-4000 Hz.
    """
    try:
        mix = _render_audio(plan)
        silent = plan.model_copy(update={"dialogue_overlays": [
            o.model_copy(update={"gain": 0.0}) for o in plan.dialogue_overlays]})
        music = _render_audio(silent)
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Voice levels not measured; keeping base voice gains: %s", error)
        return None
    levels = []
    for o in plan.dialogue_overlays:
        a = max(0, round((o.timeline_start - plan.music_start) * RATE))
        b = a + round((o.source_end - o.source_start) * RATE)
        voice = mix[a:b] - music[a:b]
        levels.append(dict(voice_db=_rms_db(voice), music_db=_rms_db(music[a:b]),
                           voice_band_db=_rms_db(_voice_band(voice)), music_band_db=_rms_db(_voice_band(music[a:b]))))
    return levels


def fitted_gains(gains, levels, target=TARGET_VOICE_OVER_MUSIC_DB, ceiling=MAX_VOICE_GAIN) -> list[float]:
    """Raise each overlay gain until its voice sits ``target`` dB over the music; never lower it."""
    return [
        g if level["voice_db"] < -80
        else round(min(max(g, g * 10 ** ((target - (level["voice_db"] - level["music_db"])) / 20)), max(g, ceiling)), 3)
        for g, level in zip(gains, levels)
    ]


DEFAULT_DUCK_DB = -4.0
MAX_DUCK_DB = 12.0  # the deepest dip a person may ask for, in dB
# Live 2026-12-10: a line at the gain ceiling sat 1.8 dB under the music and the agent only reported it. A line
# this close to the music in the voice band dips deeper under itself alone, never past the floor, on the same soft
# curve; one still this close after that gets a note.
BURIED_VOICE_OVER_MUSIC_DB = 3.0
QUIET_VOICE_OVER_MUSIC_DB = BURIED_VOICE_OVER_MUSIC_DB
BURIED_DUCK_FLOOR_DB = -8.0


def duck_gain(duck_db: float) -> float:
    """Return the music gain for a dip of ``duck_db`` (0 to -12 dB).

    :raises ValueError: The dip is positive or deeper than 12 dB.
    """
    if not -MAX_DUCK_DB <= duck_db <= 0:
        raise ValueError(f"duck_db must be 0 to -{MAX_DUCK_DB:g} dB")
    return round(10 ** (duck_db / 20), 3)


def buried_ducks(ducks: list, levels: list[dict], base: float) -> list:
    """Deepen the dip under lines sitting under ``BURIED_VOICE_OVER_MUSIC_DB`` in the voice band; others keep theirs.

    :param base: The music gain a line without its own duck uses.
    :returns: One music gain per line; a deeper one stops at ``BURIED_DUCK_FLOOR_DB``.
    """
    floor = 10 ** (BURIED_DUCK_FLOOR_DB / 20)
    deeper = []
    for duck, level in zip(ducks, levels):
        gain = base if duck is None else duck
        margin = level.get("voice_band_db", 0.0) - level.get("music_band_db", -180.0)
        if margin < BURIED_VOICE_OVER_MUSIC_DB and gain > floor:
            # The voice band dips twice (broad, then band), so each step moves the band margin twice over.
            wanted = round(max(floor, gain * 10 ** ((margin - BURIED_VOICE_OVER_MUSIC_DB) / 40)), 3)
            # Under half a dB is not heard; keep the line's dip instead of a note about nothing.
            deeper.append(wanted if wanted < gain * 10 ** (-0.5 / 20) else duck)
        else:
            deeper.append(duck)
    return deeper


def quiet_notes(levels: list[dict], duck_db: float) -> list[str]:
    """Name lines that sit close to the music in the voice band, with a deeper dip to try."""
    deeper = max(-MAX_DUCK_DB, duck_db - 2)
    return [f"line {k} sits {lv['voice_band_db'] - lv['music_band_db']:.1f} dB over the music; "
            f"pass duck_db={deeper:g} if it is hard to hear"
            for k, lv in enumerate(levels)
            if "voice_band_db" in lv and lv["voice_band_db"] - lv["music_band_db"] < QUIET_VOICE_OVER_MUSIC_DB]


def _with_mix(plan: EditPlan, gains, ducks) -> EditPlan:
    return plan.model_copy(update={"dialogue_overlays": [
        o.model_copy(update={"gain": g, "music_duck": d}) for o, g, d in zip(plan.dialogue_overlays, gains, ducks)]})


def fit_voice_mix(plan: EditPlan, duck_db: Optional[float] = None, *, fixed_gains=()) -> Optional[dict]:
    """Fit unlocked gains and preserve every explicitly requested music dip.

    The limiter squeezes a lifted voice, so levels are measured again after the change rather
    than predicted from gain ratios.
    :param duck_db: Music dip under every line (0 to -12 dB); ``None`` keeps each overlay's own.
    :param fixed_gains: Overlay indexes whose linear gains were explicitly selected.
    :returns: ``dict(gains, ducks, levels, notes)`` per overlay with the final measured levels, or
        ``None`` when FFmpeg cannot mix.
    :raises ValueError: ``duck_db`` is out of range.
    """
    ducks = ([duck_gain(duck_db)] * len(plan.dialogue_overlays) if duck_db is not None
             else [o.music_duck for o in plan.dialogue_overlays])
    levels = measure_voice_levels(_with_mix(plan, [o.gain for o in plan.dialogue_overlays], ducks))
    if levels is None:
        return None
    gains = fitted_gains([o.gain for o in plan.dialogue_overlays], levels)
    for i in fixed_gains:
        gains[i] = plan.dialogue_overlays[i].gain
    levels = measure_voice_levels(_with_mix(plan, gains, ducks))
    if levels is None:
        return None
    notes = []
    if any(d is None for d in ducks):
        suggested = buried_ducks(ducks, levels, duck_gain(DEFAULT_DUCK_DB))
        deeper = [d if d is not None else s for d, s in zip(ducks, suggested)]
        if deeper != ducks:
            notes = [f"line {k} sat {b['voice_band_db'] - b['music_band_db']:.1f} dB over the music; the music dips to "
                     f"{20 * np.log10(d):.0f} dB under it alone"
                     for k, (b, d, o) in enumerate(zip(levels, deeper, ducks)) if d != o]
            ducks = deeper
            levels = measure_voice_levels(_with_mix(plan, gains, ducks))
            if levels is None:
                return None
    return dict(gains=gains, ducks=ducks, levels=levels,
                notes=notes + quiet_notes(levels, DEFAULT_DUCK_DB if duck_db is None else duck_db))
