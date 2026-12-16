import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.effects.bed import BELOW_SONG_DB, build_bed, effects_peak_db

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
    from clipflow.application.editing.effects import source_windows

    def clip(path, start):
        return SimpleNamespace(asset_path=path, source_start=start, source_end=start + 1)

    plan = SimpleNamespace(clips=[clip("a", 12), clip("b", 10), clip("a", 10),
                                  clip("a", 12), clip("a", 22)])
    assert source_windows(plan) == [
        ("a", 9, 14, (0, 2, 3)), ("a", 21, 24, (4,)), ("b", 9, 12, (1,)),
    ]
    assert not source_windows(SimpleNamespace(clips=[]))


def test_overlapping_clip_ranges_are_separated_once():
    from clipflow.application.editing.effects import source_spans

    def clip(path, a, b):
        return SimpleNamespace(asset_path=path, source_start=a, source_end=b)
    plan = SimpleNamespace(clips=[clip("v", 10, 12), clip("v", 12.5, 13), clip("v", 30, 31), clip("w", 0.5, 1)])
    assert source_spans(plan) == [("v", 9.0, 14.0), ("v", 29.0, 32.0), ("w", 0.0, 2.0)]


@pytest.mark.parametrize("rate, mapped", [(1., True), (.5, True), (.5, False)])
def test_uniform_scene_timing(rate, mapped):
    from clipflow.application.editing.effects import _scene_piece, source_spans
    from clipflow.contracts.plan import TimelineClip
    from clipflow.contracts.time_map import TimeHandle, TimeKeyframe, TimeMap

    duration = 1 / rate
    curve = TimeMap((TimeKeyframe(0, 2, outgoing=TimeHandle(rate)),
                     TimeKeyframe(duration, 3, incoming=TimeHandle(rate))))
    clip = TimelineClip(asset_path="x", source_start=2, source_end=3,
                        timeline_start=60, timeline_end=60 + duration,
                        speed=1 if mapped else rate, time_map=curve if mapped else None)
    assert source_spans(SimpleNamespace(clips=[clip])) == [("x", 1, 4)]
    audio = np.zeros((3 * SR, 2), np.float32)
    audio[SR + SR // 4, 0] = 1
    audio[2 * SR:, 1] = 1
    piece = _scene_piece(clip, (1, audio), SR)
    assert len(piece) == round(duration * SR)
    assert np.argmax(piece[:, 0]) == round(.25 * SR / rate)
    assert not piece[:, 1].any()
    assert not np.shares_memory(piece, audio)


def test_nonlinear_scene_is_not_played_at_average_speed():
    from clipflow.application.editing.effects import _scene_piece, source_spans
    from clipflow.contracts.time_map import TimeKeyframe, TimeMap

    curve = TimeMap((TimeKeyframe(0, 0), TimeKeyframe(1, .25), TimeKeyframe(2, 1)))
    clip = SimpleNamespace(asset_path="x", source_start=0, source_end=1,
                           timeline_start=0, timeline_end=2, time_map=curve)
    assert not source_spans(SimpleNamespace(clips=[clip]))
    assert _scene_piece(clip, (0, tone(1, .2)), SR) is None


class HalfLevel:
    sample_rate = 44100

    def __init__(self):
        self.spans = []

    def effects(self, audio):
        self.spans.append(len(audio) / self.sample_rate)
        return audio * 0.5


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def test_the_song_audio_is_replaced_by_song_plus_bed(tmp_path):
    import soundfile as sf

    from clipflow.application.editing.effects import add_source_effects
    from clipflow.contracts.plan import EditPlan, TimelineClip

    source, song = tmp_path / "source.mp4", tmp_path / "song.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=64x64:d=8", "-f", "lavfi", "-i", "anoisesrc=d=8:a=0.3",
           "-shortest", "-c:a", "aac", str(source))
    ffmpeg("-f", "lavfi", "-i", "color=c=black:s=64x64:d=4", "-f", "lavfi", "-i", "sine=f=220:d=4",
           "-shortest", "-c:a", "aac", str(song))
    plan = EditPlan(music_path="m.mp3", music_end=4.0, clips=[
        TimelineClip(asset_path=str(source), source_start=2.0, source_end=3.5, timeline_start=0.0, timeline_end=1.5),
        TimelineClip(asset_path=str(source), source_start=5.0, source_end=6.0, timeline_start=1.5, timeline_end=2.5),
    ])
    separator = HalfLevel()
    bed_path = add_source_effects(plan, song, tmp_path / "effects", separator)
    assert separator.spans == pytest.approx([6.0 + 0.5], abs=0.05)  # [1, 7] merged, one pass with its gap
    bed, _ = sf.read(bed_path)
    assert np.abs(bed[: int(2.5 * 44100)]).max() > 0 and np.abs(bed[int(2.6 * 44100):]).max() == 0
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                              str(song)], capture_output=True, text=True).stdout.split()
    assert streams == ["video", "audio"] and not list(tmp_path.glob(".clipflow-effects-*"))


def test_spans_are_separated_in_one_pass_and_cut_back_to_their_own_clips(tmp_path, monkeypatch):
    import clipflow.application.editing.effects as effects

    reads = {("a", 0.0): np.full((44100, 2), 0.1, np.float32), ("b", 0.0): np.full((88200, 2), 0.2, np.float32)}
    monkeypatch.setattr(effects, "_read_audio", lambda path, sr, start=None, duration=None:
                        reads.get((path, start), np.zeros((4 * 44100, 2), np.float32) + 0.5))
    seen = {}
    monkeypatch.setattr(effects, "build_bed", lambda song, pieces, starts, sr: seen.update(pieces=pieces)
                        or np.zeros_like(song))
    clip = SimpleNamespace
    plan = SimpleNamespace(music_start=0.0, clips=[
        clip(asset_path="a", source_start=0.0, source_end=0.5, timeline_start=0.0, timeline_end=0.5),
        clip(asset_path="b", source_start=0.0, source_end=1.0, timeline_start=0.5, timeline_end=1.5)])
    separator = HalfLevel()
    assert effects.add_source_effects(plan, tmp_path / "song.mp4", tmp_path, separator) is None
    assert separator.spans == pytest.approx([1.0 + 0.5 + 2.0 + 0.5])
    assert [p[0, 0] for p in seen["pieces"]] == pytest.approx([0.05, 0.1])


def test_the_effects_bed_fades_out_with_the_song(tmp_path, monkeypatch):
    import soundfile as sf

    import clipflow.application.editing.effects as effects

    # A 4 s song: the bed must fall from full to silence over the song's closing 0.5 s, like the music.
    monkeypatch.setattr(effects, "_read_audio", lambda path, sr, start=None, duration=None:
                        np.full((4 * 44100, 2), 0.1, np.float32))
    monkeypatch.setattr(effects, "build_bed", lambda song, pieces, starts, sr: np.full_like(song, 0.2))
    monkeypatch.setattr(effects.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(effects.os, "replace", lambda *args: None)
    clip = SimpleNamespace(asset_path="a", source_start=0.0, source_end=4.0, timeline_start=0.0, timeline_end=4.0)
    bed_path = effects.add_source_effects(SimpleNamespace(music_start=0.0, clips=[clip]), tmp_path / "song.mp4",
                                          tmp_path, HalfLevel())
    bed, sr = sf.read(bed_path)
    assert np.abs(bed[: int(3.5 * sr) - 1]).min() == pytest.approx(0.2, abs=1e-3)
    assert np.abs(bed[int(3.75 * sr)]).max() == pytest.approx(0.1, abs=1e-3)
    assert np.abs(bed[-1]).max() == pytest.approx(0.0, abs=1e-3)
