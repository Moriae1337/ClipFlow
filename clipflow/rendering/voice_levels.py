"""Measure and fit dialogue loudness against the ducked music, without a model."""

import logging
import subprocess
from typing import Optional

import numpy as np

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.commands import _build_audio_filtergraph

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
