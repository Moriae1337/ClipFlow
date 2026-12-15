"""Check optional track measurements and conservative serial tail warnings."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_timeline import mix_timeline, render_mix

WINDOW = dict(track="Contact", start_s=.5, end_s=1.2)


def _plan(events, effects, duration=2):
    return AudioTimeline(duration=duration, tracks=[
        dict(name="Contact", role="sfx", events=events, effects=effects)
    ])


@pytest.mark.parametrize("mix,delta", [(0, 0), (1, 8640), (.35, 0)])
def test_track_timing_preserves_samples_and_anchor(mix, delta):
    plan = _plan([dict(path="x", at=.8, duration=1, anchor="peak")],
                 [dict(id="d", kind="delay", delay_ms=180, repeats=1, mix=mix)])
    x = np.zeros((48000, 2), np.float32)
    x[4000] = .5
    report = {}
    audio, rows = mix_timeline(plan, lambda *_: x, timing=WINDOW, diagnostics=report)
    original, old_rows = mix_timeline(plan, lambda *_: x)
    np.testing.assert_array_equal(audio, original)
    assert rows == old_rows
    timing = report["timing"]
    assert timing["before"]["sample"] == rows[0]["timeline_anchor"] == 38400
    assert timing["after"]["sample"] == 38400 + delta
    assert timing["delta_samples"] == delta and timing["uncertainty"] == []


@pytest.mark.parametrize("reason", ["multiple_events", "blended_stem", "before_tied_peaks", "after_silent"])
def test_ambiguous_track_peak_is_not_an_event_offset(reason):
    event = dict(path="x", at=.8, duration=.1)
    if reason == "blended_stem":
        event.update(stem="v", blend=.5)
    plan = _plan([event] * (2 if reason == "multiple_events" else 1), [])
    x = np.zeros((4800, 2), np.float32)
    if reason != "after_silent":
        x[0] = .25
    if reason == "before_tied_peaks":
        x[1] = .25
    report = {}
    mix_timeline(plan, lambda *_: x, timing=WINDOW, diagnostics=report)
    assert reason in report["timing"]["uncertainty"]
    assert report["timing"]["delta_ms"] is None


@pytest.mark.parametrize("change", [dict(end_s=.5), dict(end_s=3), dict(track="missing"), dict(start_s=-1)])
def test_invalid_timing_rejected_before_decode(change):
    plan = _plan([dict(path="x", at=.8, duration=.1)], [])
    with pytest.raises(ValueError):
        mix_timeline(plan, lambda *_: pytest.fail("unexpected decode"),
                     timing={**WINDOW, **change}, diagnostics={})


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
@pytest.mark.parametrize("duration,change,extra,missing", [
    (1, {}, [], 3840), (1.3, {}, [], 0), (1.08, {}, [], 0),
    (1, dict(enabled=False), [], 0), (1, dict(mix=0), [], 0),
    (1, dict(mix=dict(keys=[dict(at=0, value=0), dict(at=1, value=0)])), [], 0),
    (1, dict(gain=0), [], 0), (1.08, dict(depth_ms=1), [], 48),
    (1.1, {}, [dict(id="d", kind="delay", delay_ms=40, repeats=1)], 960),
    (1.15, {}, [dict(id="r", kind="reverb", decay_s=.1, pre_delay_ms=0)], 1439),
])
def test_serial_chorus_tail(tmp_path, duration, change, extra, missing):
    voice = dict(delay_ms=80, depth_ms=0, speed_hz=1, gain=1)
    voice.update({k: v for k, v in change.items() if k in voice})
    chorus = dict(id="late", kind="chorus", voices=[voice, dict(voice, delay_ms=100, gain=0)])
    chorus.update({k: v for k, v in change.items() if k not in voice})
    plan = _plan([dict(path="x", at=.96, duration=.04)], [chorus, *extra], duration)
    x = np.zeros((1920, 2), np.float32)
    x[-1] = .5
    sf.write(tmp_path / "x.wav", x, 48000)
    result = render_mix(plan, {"x": tmp_path / "x.wav"}, tmp_path / "out.wav")
    assert "timing" not in result
    assert bool(result.get("warnings")) == bool(missing)
    if missing:
        message, = result["warnings"]
        assert "late" in message and "Contact" in message and f"{missing} frames" in message
