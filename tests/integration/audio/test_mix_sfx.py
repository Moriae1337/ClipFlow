"""Verify timing, path boundaries and video stream copy for sound accents."""

import shutil
import subprocess

import numpy as np
import pytest

from clipflow.core.contracts.sound.audio_timeline import AudioTimeline, AudioTrack
from clipflow.core.workspace import Workspace
from clipflow.sound.mix.accents import SoundCue, _event, overlay_sounds
from clipflow.sound.mix.mix_render import place_event
from clipflow.sound.mix.pcm import RATE, decode_excerpt
from clipflow.sound.sound_timeline import mix_audio


def test_peak_alignment_reverse_and_pan():
    pcm = np.zeros((RATE, 2), dtype=np.float32)
    pcm[9600:10080] = 0.5
    cue = SoundCue(path="a.wav", at=1, reverse=True, peak_db=-12, pan=1)
    track = AudioTrack(name="Hits", role="sfx", events=[_event(cue)])
    piece, info = place_event(track, 0, lambda *_: pcm, RATE * 2)
    assert info["anchor_sample"] == round(0.795 * RATE)
    assert info["first_sample"] + np.argmax(piece[:, 1]) == RATE - 240
    assert np.max(piece[:, 1]) == pytest.approx(10 ** (-12 / 20))
    assert not np.any(piece[:, 0])
    track.events[0].at = 0
    assert place_event(track, 0, lambda *_: pcm, RATE)[1]["trimmed"]
    with pytest.raises(ValueError, match="silence"):
        place_event(track, 0, lambda *_: pcm * 0, RATE)


def test_invalid_cues_and_paths(tmp_path, monkeypatch):
    from clipflow.source import inventory

    ws = Workspace(tmp_path)
    (tmp_path / "src.mp4").touch()
    (tmp_path / "a.wav").touch()
    monkeypatch.setattr(inventory, "probe_video", lambda _: dict(duration_seconds=1, has_audio=True))
    with pytest.raises(ValueError, match="outside"):
        overlay_sounds(ws, "src.mp4", [SoundCue(path="a.wav", at=1)])
    with pytest.raises(ValueError, match="1-16"):
        overlay_sounds(ws, "src.mp4", [])
    with pytest.raises(ValueError):
        SoundCue(path="a.wav", at=float("nan"))
    with pytest.raises(ValueError, match="workspace"):
        overlay_sounds(ws, "src.mp4", [SoundCue(path="../external.wav", at=0)])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_render_preserves_frames_and_places_sound(tmp_path):
    video, audio = tmp_path / "src.mp4", tmp_path / "hit.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1",
                    "-f", "lavfi", "-i", "anullsrc=d=1", "-c:v", "mpeg4", "-c:a", "aac", str(video)],
                   check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=720:duration=0.2",
                    str(audio)], check=True)
    ws = Workspace(tmp_path)
    cues = [SoundCue(path="hit.wav", at=0.55, duck_db=-6)]
    dry = overlay_sounds(ws, video.name, cues, True)
    assert list(tmp_path.rglob("*.mp4")) == [video]
    rendered = overlay_sounds(ws, video.name, cues)
    assert rendered["cues"] == dry["cues"]
    output = tmp_path / rendered["output"]
    plan = AudioTimeline.model_validate_json((tmp_path / rendered["plan"]).read_bytes())
    assert mix_audio(ws, plan)["audio_lock"]["master_sha256"] == rendered["audio_lock"]["master_sha256"]

    def stream(path):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                                        "-c:v", "copy", "-f", "hash", "-"])

    assert stream(video) == stream(output)
    x = decode_excerpt(output, 0, 1)
    assert np.max(np.abs(x[:RATE // 4])) < 0.001
    assert np.max(np.abs(x[25920:26880])) > 0.05
