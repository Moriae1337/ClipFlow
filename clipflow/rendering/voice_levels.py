"""Measure and fit dialogue loudness against the ducked music, without a model."""

import logging
import subprocess
from typing import Optional

import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.commands import MUSIC_DUCK_GAIN, _build_audio_filtergraph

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


def measure_voice_levels(plan: EditPlan) -> Optional[list[dict]]:
    """Return voice and ducked-music dB under each overlay, or ``None`` when FFmpeg cannot mix.

    :returns: One ``dict(voice_db, music_db)`` per overlay, in overlay order.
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
        levels.append(dict(voice_db=_rms_db(mix[a:b] - music[a:b]), music_db=_rms_db(music[a:b])))
    return levels


def fitted_gains(gains, levels, target=TARGET_VOICE_OVER_MUSIC_DB, ceiling=MAX_VOICE_GAIN) -> list[float]:
    """Raise each overlay gain until its voice sits ``target`` dB over the music; never lower it."""
    return [
        g if level["voice_db"] < -80
        else round(min(max(g, g * 10 ** ((target - (level["voice_db"] - level["music_db"])) / 20)), max(g, ceiling)), 3)
        for g, level in zip(gains, levels)
    ]


# Deepest per-line music duck (about -16 dB); deeper stands out (016a: user asked for a lighter dip).
MIN_MUSIC_DUCK = 0.16


def deeper_ducks(gains, levels, ceiling=MAX_VOICE_GAIN, target=TARGET_VOICE_OVER_MUSIC_DB) -> list[Optional[float]]:
    """Return a deeper music duck for each line still under ``target`` at the gain ceiling, else ``None``."""
    return [
        max(MIN_MUSIC_DUCK, round(MUSIC_DUCK_GAIN * 10 ** ((level["voice_db"] - level["music_db"] - target) / 20), 3))
        if g >= ceiling and level["voice_db"] - level["music_db"] < target else None
        for g, level in zip(gains, levels)
    ]


def _with_mix(plan: EditPlan, gains, ducks) -> EditPlan:
    return plan.model_copy(update={"dialogue_overlays": [
        o.model_copy(update={"gain": g, "music_duck": d}) for o, g, d in zip(plan.dialogue_overlays, gains, ducks)]})


def fit_voice_mix(plan: EditPlan) -> Optional[dict]:
    """Lift quiet lines, then duck the music deeper under lines the gain ceiling left quiet.

    The limiter squeezes a lifted voice, so levels are measured again after each change rather
    than predicted from gain ratios.
    :returns: ``dict(gains, ducks, levels)`` per overlay with the final measured levels, or ``None``
        when FFmpeg cannot mix.
    """
    levels = measure_voice_levels(plan)
    if levels is None:
        return None
    gains = fitted_gains([o.gain for o in plan.dialogue_overlays], levels)
    ducks = [o.music_duck for o in plan.dialogue_overlays]
    levels = measure_voice_levels(_with_mix(plan, gains, ducks))
    if levels is None:
        return None
    deeper = deeper_ducks(gains, levels)
    if any(d is not None for d in deeper):
        ducks = [d if d is not None else old for d, old in zip(deeper, ducks)]
        levels = measure_voice_levels(_with_mix(plan, gains, ducks))
        if levels is None:
            return None
    return dict(gains=gains, ducks=ducks, levels=levels)
