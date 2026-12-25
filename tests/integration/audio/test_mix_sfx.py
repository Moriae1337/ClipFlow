"""Verify timing, path boundaries and video stream copy for sound accents."""

import shutil
import subprocess

import numpy as np
import pytest

from clipflow.agent import media_tools
from clipflow.sound.mix.accents import RATE, SoundCue, _place, decode_excerpt, mix_sfx


def test_peak_alignment_reverse_and_pan():
    pcm = np.zeros((RATE, 2), dtype=np.float32)
    pcm[9600:10080] = 0.5
    cue = SoundCue(path="a.wav", at=1, reverse=True, peak_db=-12, pan=1)
    left, _, piece, info = _place(cue, pcm, RATE * 2)
    assert info["anchor_in_excerpt"] == pytest.approx(0.795)
    assert left + np.argmax(piece[:, 1]) == RATE - 240
    assert np.max(piece[:, 1]) == pytest.approx(10 ** (-12 / 20))
    assert not np.any(piece[:, 0])
    assert _place(SoundCue(path="a.wav", at=0), pcm, RATE)[3]["trimmed"]
    with pytest.raises(ValueError, match="silent"):
        _place(cue, pcm * 0, RATE)


def test_invalid_cues_and_paths(tmp_path):
    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace

    video = tmp_path / "src.mp4"
    video.touch()
    cue = SoundCue(path="../external.wav", at=1)
    with pytest.raises(ValueError, match="outside"):
        mix_sfx(video, [(cue, video)], 1, None)
    with pytest.raises(ValueError, match="1-16"):
        mix_sfx(video, [], 1, None)
    with pytest.raises(ValueError):
        SoundCue(path="a.wav", at=float("nan"))
    jobs = EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises(ValueError, match="workspace"):
            media_tools.mix_sfx(jobs.workspace, "src.mp4", [cue])
    finally:
        jobs.close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_render_preserves_frames_and_places_sound(tmp_path):
    video, audio, output = [tmp_path / name for name in ["src.mp4", "hit.wav", "mix.mp4"]]
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1",
                    "-f", "lavfi", "-i", "anullsrc=d=1", "-c:v", "mpeg4", "-c:a", "aac", str(video)],
                   check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=720:duration=0.2",
                    str(audio)], check=True)
    cues = [(SoundCue(path="hit.wav", at=0.55, duck_db=-6), audio)]
    dry = mix_sfx(video, cues, 1, None)
    assert not output.exists()
    assert mix_sfx(video, cues, 1, output) == dry

    def stream(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                                        "-c:v", "copy", "-f", "hash", "-"])

    assert stream(video) == stream(output)
    x = decode_excerpt(output, 0, 1)
    assert np.max(np.abs(x[:RATE // 4])) < 0.001
    assert np.max(np.abs(x[25920:26880])) > 0.05
