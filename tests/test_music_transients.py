"""Physical attack timing checks independent of model interpretation."""

import numpy as np
import pytest


def test_delayed_detections_snap_to_measured_attack_not_a_fixed_offset():
    from clipflow.music.analysis.audio import refine_attack_times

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
    from clipflow.music.analysis.audio import refine_attack_times

    assert refine_attack_times(np.zeros(2000), 1000, [.5, 1]) == [.5, 1]
    assert refine_attack_times(np.ones(2000), 1000, [.5, 1]) == [.5, 1]


@pytest.mark.parametrize("frequency", [20, 30, 50, 70, 137])
def test_sustained_bass_carrier_phase_is_not_a_new_attack(frequency):
    from clipflow.music.analysis.audio import refine_attack_times

    sr = 22050
    t = np.arange(sr * 2) / sr
    y = np.sin(2 * np.pi * frequency * t)
    times = [.5, .55, .6, 1., 1.02]
    assert refine_attack_times(y, sr, times) == times


def test_attack_after_detection_cannot_authorize_an_earlier_bass_phase():
    from clipflow.music.analysis.audio import refine_attack_times

    sr = 22050
    t = np.arange(sr * 2) / sr
    y = .1 * np.sin(2 * np.pi * 50 * t)
    click_t = np.arange(1000) / sr
    start = round(1.02 * sr)
    y[start:start + len(click_t)] += np.sin(2 * np.pi * 1700 * click_t) * np.exp(-click_t * 80)
    assert refine_attack_times(y, sr, [1.]) == [1.]


def test_refinement_keeps_start_and_does_not_follow_a_distant_attack():
    from clipflow.music.analysis.audio import refine_attack_times

    y = np.zeros(2000)
    y[200:230] = 1
    assert refine_attack_times(y, 1000, [0, .5]) == [0, .5]


def test_refinement_never_exceeds_its_search_bound_or_reorders_detections():
    from clipflow.music.analysis.audio import refine_attack_times

    y = np.zeros(2000)
    y[420:450] = 1
    times = [.499, .501, .53, .6]
    result = refine_attack_times(y, 1000, times)
    assert result == sorted(result)
    assert all(0 <= old-new <= .08 + 1e-10 for old,new in zip(times,result))


def test_real_librosa_detections_are_refined_only_in_adaptive_analysis(tmp_path):
    import soundfile as sf
    from clipflow.music.analysis.audio import analyze_music_with_activity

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


def test_adaptive_recovers_track_coverage_from_explicit_onset_evidence(tmp_path,monkeypatch):
    import librosa
    import soundfile as sf
    from clipflow.music.analysis.audio import analyze_music_with_activity
    sr=22050
    y=np.zeros(sr*8,dtype=np.float32)
    for time in np.arange(.5,7.6,.5):
        start=round(time*sr)
        t=np.arange(1000)/sr
        y[start:start+len(t)]=np.sin(2*np.pi*1700*t)*np.exp(-t*80)
    path=tmp_path/'clicks.wav'
    sf.write(path,y,sr)
    tracker=librosa.beat.beat_track
    calls=[]
    def sparse_default(**kwargs):
        calls.append('onset_envelope' in kwargs)
        if 'onset_envelope' not in kwargs:
            return np.array([120.]),np.array([2,22,47])
        return tracker(**kwargs)
    monkeypatch.setattr(librosa.beat,'beat_track',sparse_default)
    adaptive=analyze_music_with_activity(str(path),target_window=8).music
    assert len(adaptive.beats)>=10 and adaptive.beats[-1].time>7
    assert calls==[False,True]
