import os
import tempfile
import numpy as np
import soundfile as sf
import pytest

from clipflow.music.analysis.audio import analyze_music_with_activity
from clipflow.music.analysis.structure import select_edit_window
from clipflow.contracts.music import MusicAnalysis


def generate_synthetic_audio(duration: float = 10.0, sr: int = 22050, bpm: float = 120.0) -> np.ndarray:
    """
    Generate synthetic audio signal with periodic beat clicks.
    """
    num_samples = int(duration * sr)
    audio = np.zeros(num_samples, dtype=np.float32)

    # 120 BPM = 2 beats per second (every 0.5s)
    beat_interval_samples = int(sr * (60.0 / bpm))

    # Add sharp burst impulses at each beat
    for beat_sample in range(0, num_samples, beat_interval_samples):
        click_len = min(1000, num_samples - beat_sample)
        t = np.linspace(0, 0.05, click_len)
        click = np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 100)
        audio[beat_sample : beat_sample + click_len] += click.astype(np.float32)

    # Add extra high-energy section from t=4s to t=7s (simulate drop)
    drop_start = int(4.0 * sr)
    drop_end = int(7.0 * sr)
    t_drop = np.linspace(0, 3.0, drop_end - drop_start)
    drop_synth = np.sin(2 * np.pi * 440 * t_drop) * 0.5
    audio[drop_start:drop_end] += drop_synth.astype(np.float32)

    # Normalize amplitude
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    return audio


def test_select_edit_window():
    # Synthetic onset envelope with peak at index 10..20
    onset = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 10.0, 10.0, 10.0, 10.0, 0.1], dtype=np.float32)
    start, end = select_edit_window(
        onset_env=onset,
        sr=10,
        hop_length=1,
        duration=1.0,
        target_window=0.4,
    )
    assert start >= 0.4 and start <= 0.6
    assert end > start


def test_analyze_music_synthetic():
    sr = 22050
    duration = 8.0
    audio_data = generate_synthetic_audio(duration=duration, sr=sr, bpm=120.0)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_path = tmp_file.name
        sf.write(tmp_path, audio_data, sr)

    try:
        analysis = analyze_music_with_activity(file_path=tmp_path, target_window=3.0, sr=sr).music

        assert isinstance(analysis, MusicAnalysis)
        assert abs(analysis.duration - duration) < 0.2
        assert analysis.bpm > 0
        assert len(analysis.beats) > 0
        assert analysis.best_end > analysis.best_start
        assert abs(analysis.best_duration - 3.0) < 0.5

        # Check new enriched fields: accent_score, sections, profile
        for b in analysis.beats:
            assert 0.0 <= b.accent_score <= 1.0

        assert len(analysis.sections) >= 2
        for sec in analysis.sections:
            assert sec.start < sec.end
            assert sec.label == "acoustic_section"
            assert sec.energy_level == "unknown"
            assert 0.0 <= sec.mean_energy <= 1.0

        assert analysis.profile is None
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_extract_track_macro_sections_synthetic():
    """Verify macro structural segmentation on a longer multi-section track."""
    from clipflow.music.analysis.audio import extract_track_macro_sections

    sr = 22050
    duration = 30.0
    audio_data = generate_synthetic_audio(duration=duration, sr=sr, bpm=120.0)

    sections = extract_track_macro_sections(y=audio_data, sr=sr, duration=duration)
    assert len(sections) >= 2
    for s in sections:
        assert 0.0 <= s.start < s.end <= duration + 0.1
        assert 0.0 <= s.mean_energy <= 1.0
        assert s.energy_level == "unknown"
