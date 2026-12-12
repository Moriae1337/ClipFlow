"""Real FFmpeg auditions retain the exact full-transcription audio interval."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from clipflow.dialogue.reviews import export_moment_audio


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_original_audition_keeps_internal_silence_and_audio_clock(tmp_path):
    rate = 44100
    samples = np.zeros((rate * 3, 2))
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    samples[:rate, :] = tone[:, None]
    samples[rate * 2 :, :] = tone[:, None]
    source = tmp_path / "source.wav"
    sf.write(source, samples, rate, subtype="PCM_16")
    shifted = tmp_path / "shifted.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-itsoffset",
            "5",
            "-i",
            str(source),
            "-c:a",
            "pcm_s16le",
            str(shifted),
        ],
        check=True,
        capture_output=True,
    )
    destination = tmp_path / "audition.wav"
    export_moment_audio(shifted, 0.5, 2.5, destination)
    actual, actual_rate = sf.read(destination, always_2d=True)
    assert actual_rate == rate and len(actual) == rate * 2
    assert np.max(np.abs(actual - samples[rate // 2 : rate * 5 // 2])) < 1e-4
    assert np.max(np.abs(actual[rate // 2 : rate * 3 // 2])) == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_audition_rejects_ranges_beyond_actual_audio_even_if_ffmpeg_succeeds(tmp_path):
    source = tmp_path / "short.wav"
    sf.write(source, np.zeros(44100), 44100)
    with pytest.raises(ValueError, match="duration"):
        export_moment_audio(source, 0.5, 2, tmp_path / "truncated.wav")
