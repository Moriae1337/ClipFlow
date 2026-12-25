"""Map outlines: a song becomes 15-30 s chapters over disjoint existing map blocks."""


import pytest

from clipflow.core.contracts.sound.music import ActivitySample, MusicActivity
from clipflow.editing.cut.song_plan import energy_profile


def activity(reason="", gaps=()):
    samples = tuple(ActivitySample(start=t, end=t + 1, energy_db=-40 + t, bass_db=0, onset_strength=0, onset_count=0)
                    for t in range(12))
    return MusicActivity(samples=samples, reliable=not reason, reason=reason, unreliable_ranges=tuple(gaps))


def test_energy_levels_span_0_to_9_and_mark_beatless_windows():
    profile = energy_profile(activity("beat_gap", gaps=[(10.0, 12.0)]), 12.0)
    assert [(w["start"], w["end"]) for w in profile] == [(0, 5), (5, 10), (10, 12)]
    assert profile[0]["level"] == 0 and profile[-1]["level"] == 9
    assert [w["beats"] for w in profile] == [True, True, False]
    assert energy_profile(activity("silent"), 12.0) == []


@pytest.mark.parametrize("frames,levels", [([], [0, 0])])
def test_energy_without_a_pulse_retains_levels_but_marks_no_coverage(frames, levels):
    from clipflow.source.music.song_analysis import prepare_music_activity

    values = [1.0] * 5 + [2.0] * 5
    evidence = prepare_music_activity(values, values, values, [], frames, sr=512, duration=10)
    assert not evidence.unreliable_ranges
    profile = energy_profile(evidence, 10)
    # Without a beat boundary the activity sample spans the entire recording.
    assert [row["level"] for row in profile] == levels
    assert [row["beats"] for row in profile] == [False, False]
