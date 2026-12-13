"""Check track filtering against an independent, untouched voice channel."""

import shutil

import numpy as np
import pytest

from clipflow.contracts.audio_effects import (
    Bitcrusher,
    Chorus,
    Compressor,
    DeEsser,
    Delay,
    Doppler,
    Drive,
    Expander,
    Flanger,
    FrequencyShifter,
    HighPass,
    LowPass,
    NoiseGate,
    ParametricEQ,
    Phaser,
    Reverb,
    ReverseDelay,
    ReverseReverb,
    RingModulation,
    ShelfEQ,
    StereoWidth,
    Stutter,
    TapeStop,
    Tremolo,
    Vibrato,
)
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_effects import apply_effects
from clipflow.rendering.audio_timeline import mix_timeline


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("model,kind", [(Phaser, "phaser"), (Flanger, "flanger")])
def test_modulation_preserves_dry_region_and_stereo_channels(model, kind):
    audio = np.zeros((96000, 2), dtype=np.float32)
    audio[:, 0] = .2 * np.sin(2 * np.pi * 440 * np.arange(len(audio)) / 48000)
    mix = dict(keys=[dict(at=0, value=0, hold=True), dict(at=.5, value=1), dict(at=1, value=1)])
    wet = apply_effects(audio, [model(id="sweep", kind=kind, mix=mix)])
    assert wet.shape == audio.shape and np.isfinite(wet).all()
    np.testing.assert_array_equal(wet[:48000], audio[:48000])
    assert not wet[:, 1].any()
    assert np.max(np.abs(wet[48000:, 0] - audio[48000:, 0])) > .01


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_frequency_shifter_moves_both_channels_by_the_same_hz():
    time = np.arange(48000)[:, None] / 48000
    audio = (.2 * np.sin(2 * np.pi * time * [440, 880])).astype(np.float32)
    for shift in (-80, 80):
        effect = FrequencyShifter(id="shift", kind="frequency_shifter", shift_hz=shift)
        wet = apply_effects(audio, [effect])
        peaks = np.abs(np.fft.rfft(wet, axis=0)).argmax(axis=0)
        np.testing.assert_array_equal(peaks, [440 + shift, 880 + shift])


def test_ring_modulation_replaces_tone_with_two_equal_sidebands():
    time = np.arange(4800) / 48000
    tone = np.sin(2 * np.pi * 440 * time).astype(np.float32)
    audio = np.column_stack((tone, tone))
    wet = apply_effects(audio, [RingModulation(id="robot", kind="ring_modulation")])
    spectrum = 2 * np.abs(np.fft.rfft(wet[:, 0])) / len(wet)
    # A 100 ms window places 330, 440 and 550 Hz at bins 33, 44 and 55.
    np.testing.assert_allclose(spectrum[[33, 44, 55]], [.5, 0, .5], atol=1e-6)


def test_doppler_retards_off_center_impulses_and_reverses_pan():
    audio = np.zeros((4000, 2), dtype=np.float32)
    audio[[1200, 2400, 3600]] = 1
    # At ±25 ms the distance is 5/4 of the minimum, adding 2.5 ms (120 frames).
    effect = Doppler(id="pass", kind="doppler", at_s=.05, speed_mps=102.9, distance_m=3.43, pan_amount=1)
    wet = apply_effects(audio, [effect])
    levels = .8 * np.sqrt([1.6, .4])
    np.testing.assert_allclose(wet[[1320, 2400, 3720]], [levels, [1, 1], levels[::-1]], atol=1e-6)
    reverse = effect.model_copy(update={"direction": "right_to_left"})
    np.testing.assert_array_equal(apply_effects(audio, [reverse]), wet[:, ::-1])


def test_vibrato_preserves_phase_across_blocks_and_stereo_balance():
    time = np.arange(48001) / 48000
    audio = np.column_stack((time, -time)).astype(np.float32)
    effect = Vibrato(id="wobble", kind="vibrato", speed_hz=4.5, depth_pct=12)
    wet = apply_effects(audio, [effect])
    # At 4.5 cycles the ramp reveals the maximum delay directly in seconds.
    expected = 1 - .12 / (np.pi * 4.5)
    np.testing.assert_allclose(wet[-1], [expected, -expected], atol=1e-7)


def test_tremolo_anchors_beat_and_hz_modes_to_the_same_peak():
    audio = np.ones((15001, 2), dtype=np.float32)
    for timing in (dict(speed_hz=4), dict(bpm=120, beats=.5)):
        effect = Tremolo(id="pulse", kind="tremolo", peak_at_s=.0625, **timing)
        wet = apply_effects(audio, [effect])
        np.testing.assert_allclose(wet[[3000, 9000, 15000]], [[1, 1], [0, 0], [1, 1]], atol=1e-7)


def test_chorus_interpolates_stereo_delay_across_blocks():
    audio = np.zeros((48032, 2), dtype=np.float32)
    audio[47960, 0] = 1
    voice = dict(delay_ms=1.03125, depth_ms=0, speed_hz=.5, gain=.7)
    wet = apply_effects(audio, [Chorus(id="pair", kind="chorus", voices=[voice])])
    expected = np.zeros_like(audio)
    expected[47960, 0] = .5
    expected[48009:48011, 0] = .25
    np.testing.assert_allclose(wet, expected, atol=1e-7)


def test_bitcrusher_holds_stereo_across_blocks_and_preserves_dry_samples():
    audio = np.zeros((48012, 2), dtype=np.float32)
    audio[0] = [.13, -.23]
    audio[47997] = [.31, -.54]
    mix = dict(keys=[dict(at=0, value=0, hold=True), dict(at=.5, value=1), dict(at=1, value=1)])
    effect = Bitcrusher(id="glitch", kind="bitcrusher", bits=4, hold_samples=9, mix=mix)
    wet = apply_effects(audio, [effect])
    np.testing.assert_array_equal(wet[0], audio[0])
    np.testing.assert_array_equal(wet[47997:48006], np.tile([.25, -.5], (9, 1)))
    assert not wet[48006:].any()


def test_stereo_width_scales_only_the_side_signal():
    audio = np.tile(np.array([[.5, -.25]], dtype=np.float32), (960, 1))
    curve = dict(keys=[dict(at=0, value=0), dict(at=.5, value=2), dict(at=1, value=1)])
    effect = StereoWidth(id="spread", kind="stereo_width", width=curve)
    wet = apply_effects(audio, [effect])
    np.testing.assert_allclose(wet.mean(axis=1), .125, atol=1e-7)
    np.testing.assert_allclose(wet[0], [.125, .125])
    np.testing.assert_allclose(wet[480], [.875, -.625])
    assert apply_effects(audio, [StereoWidth(id="dry", kind="stereo_width")]) is audio


def test_stutter_restarts_source_at_each_pitch_and_keeps_the_next_beat():
    audio = np.zeros((12200, 2), dtype=np.float32)
    audio[960, 0] = 1
    audio[12000] = .5
    effect = Stutter(id="rush", kind="stutter", start_s=0, bpm=120,
                     pattern_beats=[.25, .125, .125], semitones=[0, 0, 12])
    wet = apply_effects(audio, [effect])
    np.testing.assert_array_equal(np.flatnonzero(wet[:, 0] > .4), [960, 6960, 9480, 12000])
    np.testing.assert_array_equal(wet[12000:], audio[12000:])


def test_drive_shapes_peaks_only_during_the_wet_interval():
    audio = np.full((4800, 2), [.5, -.5], dtype=np.float32)
    mix = {"keys": [dict(at=0, value=0, hold=True), dict(at=.25, value=1, hold=True),
                    dict(at=.75, value=0), dict(at=1, value=0)]}
    for kind, expected in [("saturation", np.tanh(1)), ("distortion", 1)]:
        effect = Drive(id="rise", kind=kind, drive_db=20 * np.log10(2), output_db=0, mix=mix)
        wet = apply_effects(audio, [effect])
        np.testing.assert_array_equal(wet[:1200], audio[:1200])
        np.testing.assert_array_equal(wet[3600:], audio[3600:])
        np.testing.assert_allclose(wet[2400], [expected, -expected], atol=.002)


def test_tape_stop_slows_both_channels_and_resumes_on_the_original_beat():
    ramp = np.arange(4800, dtype=np.float32) / 4800
    audio = np.column_stack((ramp, -ramp))
    audio[3840] = 1
    stop = TapeStop(id="brake", kind="tape_stop", start_s=.01, duration_s=.04, resume_s=.08)
    wet = apply_effects(audio, [stop])
    np.testing.assert_array_equal(wet[:480], audio[:480])
    np.testing.assert_allclose(wet[1440], audio[1200])
    assert not wet[2400:3600].any()
    np.testing.assert_array_equal(wet[3840:], audio[3840:])


def test_delay_rounds_each_repeat_from_the_source():
    audio = np.zeros((6000, 2), dtype=np.float32)
    audio[10, 0] = 1
    echo = Delay(id="echo", kind="delay", bpm=137, beats=.0625, mix=1, feedback=.5)
    wet = apply_effects(audio, [echo])
    expected = 10 + np.rint(np.arange(1, 5) * 48000 * 60 / (16 * 137)).astype(int)
    np.testing.assert_array_equal(np.flatnonzero(wet[:, 0]), expected)
    np.testing.assert_allclose(wet[expected, 0], [1, .5, .25, .125])
    assert not wet[:, 1].any()


def test_reverse_delay_reverses_before_anchor_and_builds_toward_source():
    audio = np.zeros((4800, 2), dtype=np.float32)
    audio[3840 + 300, 0] = 1
    effect = ReverseDelay(id="lead", kind="reverse_delay", at_s=.08, source_s=.02,
                          delay_ms=30, repeats=3, feedback=.5, mix=1)
    wet = apply_effects(audio, [effect])
    expected = audio.copy()
    expected[[659, 2099, 3539], 0] = [.25, .5, 1]
    np.testing.assert_array_equal(wet, expected)


def test_reverse_reverb_only_adds_audio_before_the_anchor():
    audio = np.full((9600, 2), .01, dtype=np.float32)
    audio[7200] = 1
    effect = ReverseReverb(id="rise", kind="reverse_reverb", at_s=.15, lead_s=.1, source_s=.05)
    wet = apply_effects(audio, [effect])
    np.testing.assert_array_equal(wet[:2400], audio[:2400])
    assert np.max(abs(wet[2400:7200] - audio[2400:7200])) > .01
    np.testing.assert_array_equal(wet[7200:], audio[7200:])


def test_reverb_delays_and_decays_on_the_track_clock():
    audio = np.zeros((7200, 2), dtype=np.float32)
    audio[0] = 1
    room = Reverb(id="room", kind="reverb", decay_s=.1, pre_delay_ms=10, mix=1)
    wet = apply_effects(audio, [room])
    assert wet.shape == audio.shape and not wet[:480].any()
    assert np.all(wet[480] > 0)
    assert 0 < np.linalg.norm(wet[4320:4800]) < .1 * np.linalg.norm(wet[960:1440])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_compressor_links_channels_and_preserves_timing():
    audio = np.tile(np.array([.5, .125], dtype=np.float32), (4800, 1))
    effect = Compressor(id="voice", kind="compressor")
    wet = apply_effects(audio, [effect])
    assert wet.shape == audio.shape
    assert 20 * np.log10(wet[-1, 0]) == pytest.approx(-19.505, abs=.01)
    np.testing.assert_allclose(wet[:, 0], 4 * wet[:, 1])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("model,kind,db", [(Expander, "expander", -20), (NoiseGate, "noise_gate", -30)])
def test_downward_dynamics_link_channels_and_open_for_speech(model, kind, db):
    # agate in RMS mode applies the configured ratio to squared levels.
    audio = np.tile(np.array([.01, .001], dtype=np.float32), (4800, 1))
    audio[2400:, 0] = .25
    wet = apply_effects(audio, [model(id="voice", kind=kind)])
    np.testing.assert_allclose(20 * np.log10(wet[2399] / audio[2399]), db, atol=.1)
    np.testing.assert_allclose(wet[-1], audio[-1])


def test_deesser_reduces_loud_highs_and_preserves_simultaneous_low_tone():
    time = np.arange(4800) / 48000
    audio = (.3 * np.sin(2 * np.pi * time[:, None] * [8000, 500])).astype(np.float32)
    wet = apply_effects(audio, [DeEsser(id="speech", kind="deesser")])
    middle = slice(480, -480)
    ratio = np.linalg.norm(wet[middle], axis=0) / np.linalg.norm(audio[middle], axis=0)
    np.testing.assert_allclose(20 * np.log10(ratio), [-7, 0], atol=.1)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("kind,gain,expected", [("low_shelf", 6, [6, 0]), ("high_shelf", -6, [0, -6])])
def test_shelf_eq_changes_only_the_selected_side_of_the_transition(kind, gain, expected):
    time = np.arange(4800)[:, None] / 48000
    audio = (.1 * np.sin(2 * np.pi * time * [100, 10000])).astype(np.float32)
    effect = ShelfEQ(id="tone", kind=kind, frequency_hz=1000, gain_db=gain)
    wet = apply_effects(audio, [effect])
    ratio = np.linalg.norm(wet[2400:], axis=0) / np.linalg.norm(audio[2400:], axis=0)
    np.testing.assert_allclose(20 * np.log10(ratio), expected, atol=.1)


def test_parametric_eq_center_gain_and_width():
    t = np.arange(4800)[:, None] / 48000
    audio = np.sin(2 * np.pi * t * [1000, 2000]).astype(np.float32)
    for gain in (6, -6):
        band = ParametricEQ(id="mid", kind="parametric_eq", frequency_hz=1000, gain_db=gain, q=4)
        wet = apply_effects(audio, [band])
        db = 20 * np.log10(np.linalg.norm(wet[2400:], axis=0) / np.linalg.norm(audio[2400:], axis=0))
        assert abs(db[0] - gain) < .1
        assert abs(db[1]) < .3

    def steps(values):
        return {"keys": [dict(at=i / 3, value=v, hold=i < 3) for i, v in enumerate(values)]}

    sweep = ParametricEQ(id="move", kind="parametric_eq", frequency_hz=steps([1000, 2000, 2000, 2000]),
                         gain_db=steps([-6, -6, 0, 0]), q=steps([1, 4, 4, 4]))
    wet = apply_effects(audio, [sweep])
    for start, channel in [(960, 0), (2640, 1)]:
        window = slice(start, start + 480)
        db = 20 * np.log10(np.linalg.norm(wet[window], axis=0) / np.linalg.norm(audio[window], axis=0))
        assert abs(db[channel] + 6) < .1
        assert abs(db[1 - channel]) < (2 if channel == 0 else .3)
    np.testing.assert_array_equal(wet[3216:], audio[3216:])


def test_track_lowpass_blend_and_bypass():
    def read(path, offset, duration):
        samples = np.zeros((480, 2), dtype=np.float32)
        samples[0, int(path == "music")] = 1
        return samples

    def render(**settings):
        tracks = [dict(name=role, role=role, events=[dict(path=role, at=0, duration=.01)])
                  for role in ("voice", "music")]
        if settings:
            tracks[1]["effects"] = [dict(id="muffle", kind="lowpass", cutoff_hz=700, **settings)]
        return mix_timeline(AudioTimeline(duration=.01, tracks=tracks), read)[0]

    dry, wet = render(), render(mix=1)
    assert 0 < wet[0, 1] < .01
    np.testing.assert_array_equal(wet[:, 0], dry[:, 0])
    np.testing.assert_array_equal(render(enabled=False), dry)
    np.testing.assert_array_equal(render(mix=0), dry)
    np.testing.assert_allclose(render(mix=.5), (dry + wet) / 2, atol=1e-7)


def test_animated_filters_close_and_reopen():
    tone = np.sin(np.arange(4800) * np.pi / 6).astype(np.float32)
    audio = np.column_stack((tone, -tone))
    keys = [dict(at=t, value=hz) for t, hz in [(0, 18000), (.4, 500), (.6, 500), (1, 18000)]]
    wet = apply_effects(audio, [LowPass(id="dip", cutoff_hz={"keys": keys})])
    assert np.max(abs(wet[2400:2800])) < .03
    assert np.max(abs(wet[-240:])) > .95
    np.testing.assert_array_equal(wet[:, 0], -wet[:, 1])

    audio[:, 0] = np.sin(np.arange(len(audio)) * 2 * np.pi * 100 / 48000)
    keys = [dict(at=t, value=hz) for t, hz in [(0, 20), (.4, 1200), (.6, 1200), (.8, 20), (1, 20)]]
    wet = apply_effects(audio, [HighPass(id="rise", cutoff_hz={"keys": keys})])
    assert np.max(abs(wet[2400:2800, 0])) < .01
    assert np.max(abs(wet[2400:2800, 1])) > .95
    assert np.max(abs(wet[-480:, 0])) > .9
