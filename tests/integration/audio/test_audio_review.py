"""Exercise audio review on generated nonmusical signals."""

import subprocess

import numpy as np
import pytest
import soundfile as sf

from clipflow.sound.mix import mix_measure
from clipflow.sound.mix.mix_measure import levels, quiet_intervals

RATE = 48000


def _silent_video(root):
    name = "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=1",
         "-c:v", "libx264", str(root / name)], check=True, timeout=30,
    )
    return root / name


def test_timing_and_quiet():
    x = np.zeros((RATE, 2))
    x[12000, 1] = 1
    assert quiet_intervals(x, 0, -70) == [[0, .25], [.26, 1]]
    x[::480, 1] = 1
    assert levels(x, 0)["peak_s"] is None


def test_invalid_review(tmp_path):
    with pytest.raises(ValueError, match="Missing audio"):
        mix_measure.decode_window(_silent_video(tmp_path), 0, RATE)
    source = tmp_path / "sample.wav"
    sf.write(source, np.zeros((RATE, 2)), RATE)
    with pytest.raises(ValueError, match="past the audio end"):
        mix_measure.decode_window(source, RATE, 2 * RATE)


def test_a_late_excerpt_seeks_and_returns_the_same_samples(tmp_path, monkeypatch):
    source = tmp_path / "late.mov"
    noise = np.random.default_rng(4).uniform(-.4, .4, (80 * 44100, 2))
    sf.write(tmp_path / "source.wav", noise, 44100)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=32x32:r=5:d=80",
                    "-itsoffset", "0.31",
                    "-i", str(tmp_path / "source.wav"), "-map", "1:a", "-map", "0:v",
                    "-c:a", "pcm_s16le", str(source)], check=True, timeout=30)
    commands = []
    run = mix_measure.processes.check_output
    monkeypatch.setattr(mix_measure.processes, "check_output", lambda args, **kw: commands.append(args) or run(args, **kw))
    window = round(71.234 * RATE), round(73.1 * RATE)
    fast, timing = mix_measure.decode_window(source, *window)
    assert "-ss" in commands[-1]
    monkeypatch.setattr(mix_measure, "_SEEK_FROM_SECONDS", 1000)
    slow, expected = mix_measure.decode_window(source, *window)
    assert "-ss" not in commands[-1] and timing == expected
    np.testing.assert_array_equal(fast, slow)
