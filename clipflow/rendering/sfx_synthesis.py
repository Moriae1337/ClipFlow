"""Render one bounded noise-based sound effect at the mixer sample rate."""

import numpy as np
from scipy.signal import butter, sosfilt

from clipflow.contracts.sfx_synthesis import SfxRecipe
from clipflow.rendering.sfx import RATE


def render_sfx(recipe: SfxRecipe) -> np.ndarray:
    """Return mono signed 16-bit samples with silent endpoints."""
    rng = np.random.Generator(np.random.PCG64(recipe.seed))
    count = round(recipe.duration * RATE)
    time = np.linspace(0, 1, count)
    noise = rng.standard_normal(count)
    bright = recipe.brightness

    def band(source, low, high):
        sos = butter(2, [low, high], btype="bandpass", fs=RATE, output="sos")
        return sosfilt(sos, source)

    if recipe.kind == "whoosh":
        swell = np.sin(np.pi * time**1.4) ** 2
        body = band(noise, 70, 350 + 700 * bright)
        air = band(noise, 900, 2000 + 11000 * bright)
        wave = swell * (body + (0.12 + bright) * swell * air)
    elif recipe.kind == "impact":
        body = band(noise, 40, 165 + 200 * bright)
        snap = band(noise, 500, 1600 + 9000 * bright)
        wave = body * np.exp(-6 * time) + (0.1 + bright) * snap * np.exp(-48 * time)
    elif recipe.kind == "glitch":
        # Irregular sample holds and dropouts avoid a repeating pulse.
        steps = np.cumsum(rng.integers(1, 33, count))
        held = noise[np.searchsorted(steps, np.arange(count), side="right")]
        blocks = np.arange(count) // 192
        gate = rng.choice([0.08, 0.4, 1.0], size=blocks[-1] + 1)[blocks]
        wave = band(np.round(held * 3) * gate, 200, 1400 + 13500 * bright)
    elif recipe.kind == "wind":
        knots = np.linspace(0, 1, max(3, round(recipe.duration * 4)))
        gust = np.interp(time, knots, rng.uniform(0.25, 1, len(knots)))
        wave = gust * band(noise, 45, 220 + 850 * bright)
        wave += gust**2 * 0.14 * band(noise, 1200, 1800 + 5500 * bright)
    elif recipe.kind == "crackle":
        sparks = rng.random(count) < 0.004
        sparks[rng.integers(count // 4, count * 3 // 4)] = True
        wave = band(noise * sparks, 650, 3500 + 12500 * bright)
    else:
        wave = band(noise, 800 + 2200 * bright, 3200 + 9600 * bright) * np.exp(-10 * time)

    edge = {"wind": 0.08, "impact": 0.0004, "ui_click": 0.0002}.get(recipe.kind, 0.003)
    length = min(count // 2, round(RATE * edge))
    fade = np.sin(np.linspace(0, np.pi / 2, length)) ** 2
    wave[:length] *= fade
    wave[-length:] *= fade[::-1]
    peak = np.max(np.abs(wave))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Expected a finite, non-silent sound effect.")
    ceiling = int(32768 * 10 ** (recipe.peak_db / 20))
    return np.rint(wave / peak * ceiling).astype(np.int16)
