"""Music follows measured evidence and model intentions without preset story arcs."""

import inspect


def test_only_current_music_analysis_and_model_pacing_are_exposed():
    import clipflow.music as music
    from clipflow.music import analysis, models, pacing

    assert not hasattr(music, 'analyze_music')
    assert not hasattr(analysis, 'analyze_music')
    assert not hasattr(models, 'StorySlot')
    assert not hasattr(models.CutGrid, 'from_music')
    assert not hasattr(pacing, 'build_pacing_spans')
    assert not hasattr(analysis, 'find_contrast_buildup_window')
    assert not hasattr(analysis, 'extract_track_macro_sections')
    assert 'pacing' not in inspect.signature(models.CutGrid).parameters
    assert 'mode' not in inspect.signature(analysis.analyze_music_with_activity).parameters
