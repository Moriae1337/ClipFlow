"""Measured music values and clocks with a deterministic local backend."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.music import analysis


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
    monkeypatch.setattr(analysis, "librosa", operations)
    return operations


@pytest.mark.parametrize("tempo,expected", [(0, True), (120, False)])
def test_same_bpm_can_be_a_fallback_or_a_measurement(signal_operations, tempo, expected):
    signal_operations.beat.beat_track = lambda **kwargs: (tempo, np.array([0, 2, 4, 6]))
    result = analysis.analyze_music_with_activity("fake.wav")
    assert result.music.bpm == 120
    assert ("fallback_bpm" in result.activity.reason.split(",")) is expected


def test_successful_retry_clears_fallback_even_at_120_bpm(signal_operations):
    attempts = iter([(0, np.array([])), (120, np.array([0, 2, 4, 6]))])
    signal_operations.beat.beat_track = lambda **kwargs: next(attempts)
    result = analysis.analyze_music_with_activity("fake.wav")
    assert result.music.bpm == 120 and len(result.music.beats) == 4
    assert "fallback_bpm" not in result.activity.reason


def test_analysis_bass_failure_uses_onset_accent(signal_operations):
    def fail(**kwargs):
        raise RuntimeError("bass unavailable")

    signal_operations.feature.melspectrogram = fail
    result = analysis.analyze_music_with_activity("fake.wav", target_window=30).music
    assert [b.accent_score for b in result.beats] == pytest.approx([0, 0.8, 0.2, 0])


def test_empty_onset_envelope_keeps_default_beat_strength(signal_operations):
    signal_operations.onset.onset_strength = lambda **kwargs: np.array([])
    signal_operations.onset.onset_detect = lambda **kwargs: np.array([], dtype=int)
    result = analysis.analyze_music_with_activity("fake.wav", target_window=30).music
    assert [b.strength for b in result.beats] == [0.5] * 4
    assert [b.accent_score for b in result.beats] == [0.5] * 4
    assert result.onsets == []


def test_accent_downbeats_preserve_even_index_and_four_beat_rules(signal_operations):
    signal_operations.feature.melspectrogram = lambda **kwargs: np.ones((2, 8))
    signal_operations.beat.beat_track = lambda **kwargs: (120, np.array([0, 1, 3, 4, 5, 7]))
    result = analysis.analyze_music_with_activity("fake.wav", target_window=30).music
    assert [b.is_downbeat for b in result.beats] == [True, False, True, False, True, False]
    assert [b.accent_score for b in result.beats] == pytest.approx([0.4, 0.52, 1, 0.52, 0.64, 0.76])


def test_activity_short_audio_never_extends_past_real_duration(signal_operations):
    signal_operations.get_duration = lambda **kwargs: 0.05
    prepared = analysis.analyze_music_with_activity("short.wav")
    assert prepared.music.duration == prepared.music.best_end == 0.05
    assert prepared.activity.samples[-1].end == 0.05


def test_current_analysis_decodes_once_without_fabricated_profile(signal_operations):
    original = signal_operations.load
    calls = []

    def load(path, sr):
        calls.append(path)
        return original(path, sr)

    signal_operations.load = load
    prepared = analysis.analyze_music_with_activity("fake.wav", target_window=4)
    assert calls == ["fake.wav"]
    assert (prepared.music.best_start, prepared.music.best_end) == (2, 6)
    assert prepared.activity.samples[0].start == 0
    assert prepared.activity.samples[-1].end == 30


@pytest.mark.parametrize(
    "values,duration,window,expected",
    [
        ([0, 1, 4, 4, 0, 0], 6, 2, (2.0, 4.0)),
        ([3, 3, 3, 3], 4, 2, (0.0, 2.0)),
        ([1, 2], 1, 2, (0.0, 1.0)),
        ([1, 2], 6, 3, (0.0, 6.0)),
    ],
)
def test_measured_window_retains_ties_and_source_bounds(values, duration, window, expected):
    assert analysis.select_edit_window(np.array(values), duration, window, sr=1, hop_length=1) == expected
