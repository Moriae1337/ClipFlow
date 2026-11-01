"""Music follows measured evidence and model intentions without preset story arcs."""

import inspect

import numpy as np


def test_only_current_music_analysis_and_model_pacing_are_exposed():
    import clipflow.music as music
    from clipflow.music import models, pacing
    from clipflow.music.analysis import audio, structure

    assert not hasattr(music, 'analyze_music')
    assert not hasattr(audio, 'analyze_music')
    assert not hasattr(models, 'StorySlot')
    assert not hasattr(models.CutGrid, 'from_music')
    assert not hasattr(pacing, 'build_pacing_spans')
    assert not hasattr(structure, 'find_contrast_buildup_window')
    assert 'pacing' not in inspect.signature(models.CutGrid).parameters
    assert 'mode' not in inspect.signature(audio.analyze_music_with_activity).parameters


def test_section_observations_do_not_invent_drop_or_narrative_roles():
    from clipflow.music.analysis import structure

    class Features:
        def chroma_stft(self, **kwargs):
            return np.zeros((12, 8))

        def mfcc(self, **kwargs):
            return np.zeros((12, 8))

    class Segments:
        def agglomerative(self, features, k):
            return np.array([0, 4])

    class Backend:
        feature, segment = Features(), Segments()

        def frames_to_time(self, frames, sr):
            return frames

        def times_like(self, values, sr):
            return np.arange(len(values))

    sections = structure.extract_track_macro_sections(
        np.zeros(512 * 30), 512, 30,
        rms=np.array([1, 1, 1, 1, 4, 4, 4, 4]),
        bass_env=np.array([1, 1, 1, 1, 4, 4, 4, 4]), librosa_module=Backend())
    assert sections
    assert all(s.label == 'acoustic_section' and s.energy_level == 'unknown' for s in sections)
    assert sections[0].mean_energy < sections[-1].mean_energy


def test_failed_section_detection_returns_missing_evidence_not_two_fake_halves():
    from clipflow.music.analysis import structure

    class BrokenBackend:
        def __getattr__(self, name):
            raise RuntimeError('unavailable evidence')

    assert structure.extract_track_macro_sections(
        np.zeros(512 * 30), 512, 30, librosa_module=BrokenBackend()) == []
