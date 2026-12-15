"""Exercise audio processor boundaries with deterministic noise and impulses."""

import shutil
from typing import get_args

import numpy as np
import pytest

from clipflow.contracts.audio_effects import AudioEffect, Chorus, Delay
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_effects import apply_effects
from clipflow.rendering.audio_timeline import mix_timeline, render_mix

SETTINGS = {
    "lowpass": dict(cutoff_hz=1300),
    "highpass": dict(cutoff_hz=220),
    "parametric_eq": dict(frequency_hz=1500, gain_db=4),
    "low_shelf": dict(frequency_hz=400, gain_db=4),
    "high_shelf": dict(frequency_hz=3200, gain_db=-3),
    "delay": dict(delay_ms=70, feedback=0, mix=1),
    "reverse_delay": dict(at_s=1, source_s=.1, delay_ms=160),
    "reverse_reverb": dict(at_s=1, lead_s=.6),
    "stereo_width": dict(width=2),
    "tape_stop": dict(start_s=.6, duration_s=.3, resume_s=1.1),
    "stutter": dict(start_s=.6, bpm=100, pattern_beats=[.25, .25]),
    "tremolo": dict(speed_hz=3),
    "frequency_shifter": dict(shift_hz=75),
    "chorus": dict(voices=[dict(delay_ms=22, depth_ms=4, speed_hz=.7, gain=.6)]),
    "doppler": dict(at_s=1),
    "bitcrusher": dict(bits=2, hold_samples=128),
}
KINDS = [k for model in get_args(AudioEffect) for k in get_args(model.model_fields["kind"].annotation)]
EXTERNAL = {"frequency_shifter", "phaser", "flanger", "compressor", "expander", "noise_gate"}


@pytest.mark.parametrize("kind", KINDS)
def test_processor_replay_bypass_and_silence(kind):
    if kind in EXTERNAL and not shutil.which("ffmpeg"):
        pytest.skip("Needs FFmpeg")
    effect = dict(id="test", kind=kind, **SETTINGS.get(kind, {}))
    plan = AudioTimeline(duration=2, tracks=[dict(name="a", role="sfx", effects=[effect],
                                                 events=[dict(path="x", at=0, duration=2)])])
    x = np.random.default_rng(1504).normal(0, .09, (96000, 2)).astype("float32")
    x[:4800] = 0
    x[4800:24000] *= .02
    x[48000] = [.8, -.5]
    original = x.copy()
    fx = plan.tracks[0].effects[0]
    wet = apply_effects(x, [fx])
    assert wet.shape == x.shape and np.isfinite(wet).all()
    assert not np.array_equal(wet, original)
    restored = AudioTimeline.model_validate_json(plan.model_dump_json())
    np.testing.assert_array_equal(apply_effects(x, restored.tracks[0].effects), wet)
    for bypass in (dict(enabled=False), dict(mix=0)):
        np.testing.assert_array_equal(apply_effects(x, [fx.model_copy(update=bypass)]), original)
    assert not apply_effects(np.zeros_like(x), [fx]).any()
    np.testing.assert_array_equal(x, original)
    if kind == "delay":
        np.testing.assert_array_equal(wet[3360:], x[:-3360])
    if kind in {"reverse_delay", "reverse_reverb"}:
        np.testing.assert_array_equal(wet[48000:], x[48000:])
    if kind in {"tape_stop", "stutter"}:
        np.testing.assert_array_equal(wet[52800:], x[52800:])
    if kind == "stereo_width":
        np.testing.assert_allclose(wet.mean(axis=1), x.mean(axis=1), atol=1e-7)


@pytest.mark.parametrize("kind", ["lowpass", "highpass", "chorus", "delay", "bitcrusher",
                                  "stereo_width", "deesser", "reverb", "tremolo"])
@pytest.mark.parametrize("frames", [1, 47, 48001])
def test_end_impulse_remains_finite_and_channel_symmetric(kind, frames):
    model = next(m for m in get_args(AudioEffect) if kind in get_args(m.model_fields["kind"].annotation))
    fx = model(id="edge", kind=kind, **SETTINGS.get(kind, {}))
    x = np.zeros((frames, 2), dtype=np.float32)
    x[-1] = [.5, -.25]
    wet = apply_effects(x, [fx])
    assert wet.shape == x.shape and np.isfinite(wet).all()
    np.testing.assert_allclose(apply_effects(x[:, ::-1].copy(), [fx]), wet[:, ::-1], atol=1e-7)


def test_wet_chorus_can_switch_for_one_sample_at_block_boundary():
    x = np.zeros((96000, 2), dtype=np.float32)
    x[47951:47954] = [.5, -.25]
    curve = dict(keys=[dict(at=0, value=0, hold=True), dict(at=.5, value=1, hold=True),
                       dict(at=48001/96000, value=0), dict(at=1, value=0)])
    fx = Chorus(id="edge", kind="chorus", mix=curve,
                voices=[dict(delay_ms=1, depth_ms=0, speed_hz=5, gain=1)])
    wet = apply_effects(x, [fx])
    np.testing.assert_array_equal(np.flatnonzero((wet != x).any(axis=1)), [48000])
    np.testing.assert_allclose(wet[48000], x[47952] / 1.7)


def _chorus_pair(frame, *, mix=1, serial=False):
    """Compare a one-second impulse source with a 300 ms zero-padded control."""
    effects = [Chorus(id="c", kind="chorus", mix=mix,
                      voices=[dict(delay_ms=80, depth_ms=0, speed_hz=1, gain=1)])]
    if serial:
        effects.append(Delay(id="d", kind="delay", delay_ms=40, repeats=1, mix=1))
    x = np.zeros((62400, 2), np.float32)
    x[frame] = [.5, -.25]
    return apply_effects(x[:48000], effects), apply_effects(x, effects)


@pytest.mark.parametrize("frame,serial,expected", [
    (24000, False, [24000, 27840]),
    (44159, False, [44159, 47999]),
    (44160, False, [44160, 48000]),
    (47999, False, [47999, 51839]),
    (43000, True, [44920, 48760]),
])
def test_chorus_copy_at_last_frame_and_beyond(frame, serial, expected):
    short, long = _chorus_pair(frame, serial=serial)
    np.testing.assert_array_equal(np.flatnonzero(long[:, 0]), expected)
    np.testing.assert_array_equal(short, long[:48000])


def test_padding_changes_the_clock_of_normalized_chorus_keys():
    mix = dict(keys=[dict(at=0, value=0, hold=True), dict(at=.9, value=1), dict(at=1, value=1)])
    short, long = _chorus_pair(42000, mix=mix)
    np.testing.assert_array_equal(np.flatnonzero(short[:, 0]), [42000, 45840])
    np.testing.assert_array_equal(np.flatnonzero(long[:, 0]), [42000])


def test_reversal_then_rate_then_normalization_precede_peak_alignment():
    x = np.zeros((4800, 2), dtype=np.float32)
    x[3599] = [.25, -.5]
    event = dict(path="impulse", duration=.1, at=.05, reverse=True, rate=2,
                 normalize="peak", level_db=-12, anchor="peak")
    plan = AudioTimeline(duration=.1, tracks=[dict(name="click", role="sfx", events=[event])])
    wet, rows = mix_timeline(plan, lambda *_: x)
    assert rows[0]["anchor_sample"] == 600
    assert np.argmax(np.abs(wet)) // 2 == 2400
    np.testing.assert_allclose(wet[2400], np.array([.5, -1]) * 10**(-12/20), rtol=1e-6)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("enabled,duck,warn", [(True, -6, True), (False, -6, False), (True, 0, False)])
def test_two_ducking_controls_are_reported_only_when_active(tmp_path, enabled, duck, warn):
    import soundfile as sf

    path = tmp_path / "noise.wav"
    sf.write(path, np.random.default_rng(4).normal(0, .05, 48000), 48000)
    event = dict(path="noise", at=0, duration=1)
    effect = dict(kind="compressor", id="c", enabled=enabled, sidechain_track="control")
    plan = AudioTimeline(duration=1, tracks=[
        dict(name="bed", role="music", events=[event], effects=[effect]),
        dict(name="control", role="sfx", events=[dict(**event, duck_db=duck)]),
    ])
    result = render_mix(plan, {"noise": path}, tmp_path / "out.wav")
    assert any("duck_db" in message for message in result.get("warnings", [])) == warn
