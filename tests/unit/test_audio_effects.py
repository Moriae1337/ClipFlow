"""Check track filtering against an independent, untouched voice channel."""

import numpy as np

from clipflow.contracts.audio_effects import LowPass
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.rendering.audio_effects import apply_effects
from clipflow.rendering.audio_timeline import mix_timeline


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


def test_animated_lowpass_closes_and_reopens():
    tone = np.sin(np.arange(4800) * np.pi / 6).astype(np.float32)
    audio = np.column_stack((tone, -tone))
    keys = [dict(at=t, value=hz) for t, hz in [(0, 18000), (.4, 500), (.6, 500), (1, 18000)]]
    wet = apply_effects(audio, [LowPass(id="dip", cutoff_hz={"keys": keys})])
    assert np.max(abs(wet[2400:2800])) < .03
    assert np.max(abs(wet[-240:])) > .95
    np.testing.assert_array_equal(wet[:, 0], -wet[:, 1])
