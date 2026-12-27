import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.sound.source_effects import BELOW_SONG_DB, build_bed, effects_peak_db

SR = 8000


def tone(seconds, level, freq=440.0):
    t = np.arange(int(seconds * SR)) / SR
    wave = level * np.sin(2 * np.pi * freq * t)
    return np.stack([wave, wave], axis=1)


def test_a_quiet_clip_is_skipped_and_loud_ones_keep_their_ratio():
    song = tone(6, 0.5, 220)
    punch, steps, hush = tone(1, 0.2), tone(1, 0.05), tone(1, 0.0005)
    bed = build_bed(song, [punch, steps, hush, None], [0.5, 2.5, 4.5, 5.0], SR)

    def peak(a, b):
        return np.abs(bed[int(a * SR):int(b * SR)]).max()
    assert peak(4.5, 5.5) == 0  # quiet and missing pieces add nothing
    # One shared gain: the punch stays louder than the steps.
    assert peak(0.6, 1.4) > 2 * peak(2.6, 3.4) > 0


def test_effects_never_come_closer_than_the_margin_to_the_song():
    song = np.concatenate([tone(2, 0.5, 220), tone(2, 0.01, 220)])
    bed = build_bed(song, [tone(4, 0.9)], [0.0], SR)
    window = int(0.2 * SR)
    for a in range(window, len(song) - 2 * window, window):
        s = np.sqrt(np.mean(song[a:a + window] ** 2))
        b = np.sqrt(np.mean(bed[a:a + window] ** 2))
        # Holds right across the song's sudden drop at 2 s, not only inside steady parts.
        assert 20 * np.log10(s / b) >= BELOW_SONG_DB - 1


def test_peak_of_a_too_short_piece_counts_as_silent():
    assert effects_peak_db(np.zeros((100, 2))) == -120.0


def test_source_windows_retain_repeated_and_reordered_shots():
    from clipflow.sound.source_effects import source_windows

    def clip(path, start):
        return SimpleNamespace(asset_path=path, source_start=start, source_end=start + 1)

    plan = SimpleNamespace(clips=[clip("a", 12), clip("b", 10), clip("a", 10),
                                  clip("a", 12), clip("a", 22)])
    assert source_windows(plan) == [
        ("a", 9, 14, (0, 2, 3)), ("a", 21, 24, (4,)), ("b", 9, 12, (1,)),
    ]
    assert not source_windows(SimpleNamespace(clips=[]))


class HalfLevel:
    sample_rate = 44100

    def __init__(self):
        self.spans = []

    def effects(self, audio):
        self.spans.append(len(audio) / self.sample_rate)
        return audio * 0.5


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def test_scene_bed_is_audible_in_the_preview(tmp_path):
    import soundfile as sf

    from clipflow.core.contracts.plan import EditPlan, TimelineClip
    from clipflow.editing.project.preview import render_preview
    from clipflow.sound.source_effects import prepare_source_effects, read_audio

    source, song = tmp_path / "source.mp4", tmp_path / "song.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:d=8", "-f", "lavfi", "-i", "anoisesrc=d=8:a=0.3",
           "-shortest", "-c:a", "aac", str(source))
    ffmpeg("-f", "lavfi", "-i", "color=c=black:s=64x64:d=4", "-f", "lavfi", "-i", "sine=f=220:d=4",
           "-shortest", "-c:a", "aac", str(song))
    plan = EditPlan(music_path=str(song), music_end=4.0, clips=[
        TimelineClip(asset_path=str(source), source_start=2.0, source_end=3.5, timeline_start=0.0, timeline_end=1.5),
        TimelineClip(asset_path=str(source), source_start=5.0, source_end=6.0, timeline_start=1.5, timeline_end=2.5),
    ])
    separator = HalfLevel()
    bed_path = prepare_source_effects(plan, tmp_path / "effects", separator)
    assert separator.spans == pytest.approx([6.0 + 0.5], abs=0.05)  # [1, 7] merged, one pass with its gap
    bed, _ = sf.read(bed_path)
    assert np.abs(bed[: int(2.5 * 44100)]).max() > 0 and np.abs(bed[int(2.6 * 44100):]).max() == 0
    preview = tmp_path / "preview.mp4"
    render_preview(plan, str(preview), 64, 64, 25, scene_path=str(bed_path))
    audio = read_audio(str(preview), 44100, 0, 4)
    delta = audio - read_audio(str(song), 44100, 0, 4)
    assert np.std(delta[:44100]) > 5 * np.std(delta[-44100:])


def test_spans_are_separated_in_one_pass_and_cut_back_to_their_own_clips(tmp_path, monkeypatch):
    import clipflow.sound.source_effects as effects

    reads = {("a", 0.0): np.full((44100, 2), 0.1, np.float32), ("b", 0.0): np.full((88200, 2), 0.2, np.float32)}
    monkeypatch.setattr(effects, "_reference_mix", lambda plan, sr: np.full((4 * sr, 2), 0.5, np.float32))
    monkeypatch.setattr(effects, "read_audio", lambda path, sr, start=None, duration=None:
                        reads.get((path, start), np.zeros((4 * 44100, 2), np.float32) + 0.5))
    seen = {}
    monkeypatch.setattr(effects, "build_bed", lambda song, pieces, starts, sr: seen.update(pieces=pieces)
                        or np.zeros_like(song))
    clip = SimpleNamespace
    plan = SimpleNamespace(music_start=0.0, clips=[
        clip(asset_path="a", source_start=0.0, source_end=0.5, timeline_start=0.0, timeline_end=0.5),
        clip(asset_path="b", source_start=0.0, source_end=1.0, timeline_start=0.5, timeline_end=1.5)])
    separator = HalfLevel()
    assert effects.prepare_source_effects(plan, tmp_path, separator) is None
    assert separator.spans == pytest.approx([1.0 + 0.5 + 2.0 + 0.5])
    assert [p[0, 0] for p in seen["pieces"]] == pytest.approx([0.05, 0.1])


def test_the_effects_bed_keeps_its_level_to_the_end(tmp_path, monkeypatch):
    import soundfile as sf

    import clipflow.sound.source_effects as effects

    monkeypatch.setattr(effects, "_reference_mix", lambda plan, sr: np.full((4 * sr, 2), 0.5, np.float32))
    monkeypatch.setattr(effects, "read_audio", lambda path, sr, start=None, duration=None:
                        np.full((4 * 44100, 2), 0.1, np.float32))
    monkeypatch.setattr(effects, "build_bed", lambda song, pieces, starts, sr: np.full_like(song, 0.2))
    clip = SimpleNamespace(asset_path="a", source_start=0.0, source_end=4.0, timeline_start=0.0, timeline_end=4.0)
    plan = SimpleNamespace(music_start=0.0, clips=[clip])
    bed_path = effects.prepare_source_effects(plan, tmp_path, HalfLevel())
    bed, sr = sf.read(bed_path)
    assert sr == 44100 and np.abs(bed).min() == pytest.approx(0.2, abs=1e-3)
