"""Raw acoustic measurements have explicit reliability boundaries."""
import numpy as np
import pytest
from clipflow.music.analysis.audio import prepare_music_activity

def test_activity_aggregates_original_clock_and_counts_without_mutation():
    rms = np.array([.1, .1, 1, 1, .01, .01])
    bass = rms ** 2
    onset = np.array([0, .2, .4, .6, 0, 0])
    original = [item.copy() for item in (rms, bass, onset)]
    result = prepare_music_activity(rms, bass, onset, np.array([1, 3]),
                                           np.array([0, 2, 4]), sr=512, duration=6)
    assert result.reliable and result.reason == "ok"
    assert [(s.start, s.end) for s in result.samples] == [(0, 2), (2, 4), (4, 6)]
    assert [s.energy_db for s in result.samples] == pytest.approx([-20, 0, -40])
    assert [s.bass_db for s in result.samples] == pytest.approx([-20, 0, -40])
    assert [s.onset_count for s in result.samples] == [1, 1, 0]
    assert [s.onset_strength for s in result.samples] == pytest.approx([.1, .5, 0])
    for actual, expected in zip((rms, bass, onset), original):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("silent,frames,beats,reason", [
    (True, 12, [0, 2, 4, 6, 8, 10], "silent"),
    (False, 0, [], "empty_features"),
    (False, 3, [0, 2, 4], "incomplete_features"),
    (False, 12, [0, 1, 2, 3, 10, 11], "beat_gap"),
    (False, 12, [], "insufficient_beats"),
])
def test_unreliable_evidence_is_explicit_and_finite(silent, frames, beats, reason):
    values = np.full(frames, 0 if silent else .1)
    result = prepare_music_activity(values, values, values, np.array([]), np.array(beats),
                                           sr=512, duration=12)
    assert not result.reliable
    assert reason in result.reason
    assert all(np.isfinite(s.energy_db) and np.isfinite(s.bass_db) for s in result.samples)


def test_long_edge_gaps_are_visible_and_not_counted_as_ordinary_beats():
    values = np.full(30, .1)
    activity = prepare_music_activity(values, values, values, np.array([]),
        np.array([10, 11, 12]), sr=512, duration=30)
    assert not activity.reliable and "beat_gap" in activity.reason
    assert activity.unreliable_ranges == ((0, 10), (12, 30))
