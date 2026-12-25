"""Check beat grids, activity and transients of a song."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.source.music import song_analysis
from clipflow.source.music.song_analysis import prepare_music_activity


@pytest.fixture
def signal_operations(monkeypatch):
    """Replace only librosa's media/feature boundary; retain all music algorithms."""
    onset = np.array([0, 0.2, 0.8, 1, 0.2, 0.4, 0, 0.6])
    energy = np.array([1, 1, 1, 1, 4, 4, 4, 4])
    operations = SimpleNamespace(
        load=lambda path, sr: (np.zeros(512 * 30), 512),
        get_duration=lambda **kwargs: 30,
        beat=SimpleNamespace(beat_track=lambda **kwargs: (np.array([0.0]), np.array([0, 2, 4, 6]))),
        onset=SimpleNamespace(
            onset_strength=lambda **kwargs: onset, onset_detect=lambda **kwargs: np.array([1, 3, 7])
        ),
        feature=SimpleNamespace(
            rms=lambda **kwargs: np.array([energy]),
            melspectrogram=lambda **kwargs: np.array([energy, energy]),
            chroma_stft=lambda **kwargs: np.zeros((12, 8)),
            mfcc=lambda **kwargs: np.zeros((12, 8)),
        ),
        segment=SimpleNamespace(agglomerative=lambda features, k: np.array([0, 4])),
        frames_to_time=lambda frames, sr: np.asarray(frames, dtype=float),
        time_to_frames=lambda time, sr: int(time),
        times_like=lambda values, sr: np.arange(len(values)),
    )
    monkeypatch.setattr(song_analysis, "librosa", operations)
    return operations


def test_successful_retry_clears_fallback_even_at_120_bpm(signal_operations):
    attempts = iter([(0, np.array([])), (120, np.array([0, 2, 4, 6]))])
    signal_operations.beat.beat_track = lambda **kwargs: next(attempts)
    result = song_analysis.analyze_music_with_activity("fake.wav")
    assert result.music.bpm == 120 and len(result.music.beats) == 4
    assert "fallback_bpm" not in result.activity.reason


def test_analysis_bass_failure_uses_onset_accent(signal_operations):
    def fail(**kwargs):
        raise RuntimeError("bass unavailable")

    signal_operations.feature.melspectrogram = fail
    result = song_analysis.analyze_music_with_activity("fake.wav", target_window=30).music
    assert [b.accent_score for b in result.beats] == pytest.approx([0, 0.8, 0.2, 0])


def test_accent_downbeats_preserve_even_index_and_four_beat_rules(signal_operations):
    signal_operations.feature.melspectrogram = lambda **kwargs: np.ones((2, 8))
    signal_operations.beat.beat_track = lambda **kwargs: (120, np.array([0, 1, 3, 4, 5, 7]))
    result = song_analysis.analyze_music_with_activity("fake.wav", target_window=30).music
    assert [b.is_downbeat for b in result.beats] == [True, False, True, False, True, False]
    assert [b.accent_score for b in result.beats] == pytest.approx([0.4, 0.52, 1, 0.52, 0.64, 0.76])


def test_activity_short_audio_never_extends_past_real_duration(signal_operations):
    signal_operations.get_duration = lambda **kwargs: 0.05
    prepared = song_analysis.analyze_music_with_activity("short.wav")
    assert prepared.music.duration == prepared.music.best_end == 0.05
    assert prepared.activity.samples[-1].end == 0.05


@pytest.mark.parametrize(
    "values,duration,window,expected",
    [
        ([0, 1, 4, 4, 0, 0], 6, 2, (2.0, 4.0)),
    ],
)
def test_measured_window_retains_ties_and_source_bounds(values, duration, window, expected):
    assert song_analysis.select_edit_window(np.array(values), duration, window, sr=1, hop_length=1) == expected


def music(beat=0.58, start=50.0, count=40):
    beats = [SimpleNamespace(time=round(start + i * beat, 6), accent_score=1.0) for i in range(count)]
    return SimpleNamespace(beats=beats, onsets=[], best_start=start, best_end=start + beat * (count - 1))


def test_one_beat_holds_put_every_cut_on_a_beat():
    # 89d6c518: 16 shots in 15 s at 0.58 s beats left 4 cuts off-beat under the 0.8 s minimum.
    from clipflow.editing.cut.sequence_timing import CUT_MIN_HOLD_SECONDS, time_ordered_sequence

    song = music()
    beats = {b.time for b in song.beats}
    start, duration = 50.0, 0.58 * 25
    spans = [[(0.0, 3.0)]] * 25
    timing = time_ordered_sequence(song, spans, duration=duration, fixed_start=start, min_hold=CUT_MIN_HOLD_SECONDS)
    assert all(round(t, 6) in beats for t in timing["boundaries"][1:-1])
    with pytest.raises(ValueError):
        time_ordered_sequence(song, spans, duration=duration, fixed_start=start, min_hold=0.8)


@pytest.mark.parametrize("silent,frames,beats,reason", [
        (False, 0, [], "empty_features"),
    ])
def test_unreliable_evidence_is_explicit_and_finite(silent, frames, beats, reason):
    values = np.full(frames, 0 if silent else .1)
    result = prepare_music_activity(values, values, values, np.array([]), np.array(beats),
                                           sr=512, duration=12)
    assert not result.reliable
    assert reason in result.reason
    assert all(np.isfinite(s.energy_db) and np.isfinite(s.bass_db) for s in result.samples)


def test_delayed_detections_snap_to_measured_attack_not_a_fixed_offset():
    from clipflow.source.music.song_analysis import refine_attack_times

    sr = 22050
    y = np.zeros(sr * 2)
    for time in (.5, 1.0):
        start = round(time * sr)
        t = np.arange(1000) / sr
        y[start:start + len(t)] = np.sin(2 * np.pi * 1700 * t) * np.exp(-t * 80)
    result = refine_attack_times(y, sr, [.546, 1.069, 1.5])
    assert result[:2] == pytest.approx([.5, 1.0], abs=.006)
    assert result[2] == 1.5


def test_silence_and_steady_audio_do_not_invent_earlier_attacks():
    from clipflow.source.music.song_analysis import refine_attack_times

    assert refine_attack_times(np.zeros(2000), 1000, [.5, 1]) == [.5, 1]
    assert refine_attack_times(np.ones(2000), 1000, [.5, 1]) == [.5, 1]


def test_real_librosa_detections_are_refined_only_in_adaptive_analysis(tmp_path):
    import soundfile as sf

    from clipflow.source.music.song_analysis import analyze_music_with_activity

    sr = 22050
    y = np.zeros(sr * 4, dtype=np.float32)
    attacks = np.arange(.5, 3.6, .5)
    for time in attacks:
        start = round(time * sr)
        t = np.arange(1000) / sr
        y[start:start + len(t)] = np.sin(2 * np.pi * 1700 * t) * np.exp(-t * 80)
    path = tmp_path / "clicks.wav"
    sf.write(path, y, sr)
    import librosa
    loaded, _ = librosa.load(path, sr=sr)
    coarse = librosa.onset.onset_detect(onset_envelope=librosa.onset.onset_strength(y=loaded, sr=sr),
                                       sr=sr, units="time")
    adaptive = analyze_music_with_activity(str(path), target_window=4).music
    before = [min(abs(attacks - time)) for time in coarse]
    after = [min(abs(attacks - p.time)) for p in adaptive.onsets]
    assert np.median(before) > .008
    assert np.mean(after) < np.mean(before)
    assert np.max(after) <= np.max(before)
    assert adaptive.model_dump() == analyze_music_with_activity(str(path), target_window=4).music.model_dump()
