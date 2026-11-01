"""Adaptive cuts select original beats and preserve exact shared time bounds."""

import pytest

from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.music.models import PacingSpan


def test_auto_selector_changes_stride_using_actual_beats_only():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=30, bpm=120, best_start=10, best_end=22,
        beats=[BeatPoint(time=10 + i * .5) for i in range(25)],
        onsets=[BeatPoint(time=11.1, strength=1)])
    spans = (PacingSpan(10, 14, "low", 4, .1, "low"),
             PacingSpan(14, 22, "high", 1, .9, "high"))
    original = music.model_dump()
    points = select_cut_points(music, spans, .35, .8)
    assert [point.time for point in points[:4]] == [10, 12, 14, 14.5]
    assert points[-1].time == 22
    assert all(point in music.beats for point in points)
    assert music.model_dump() == original
    assert points == select_cut_points(music, spans, .35, .8)


def test_activity_change_affects_the_next_eligible_beat():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=8, bpm=120, best_end=8,
                          beats=[BeatPoint(time=i * .5) for i in range(17)])
    spans = (PacingSpan(0, 1, "low", 4, .1, "low"), PacingSpan(1, 8, "high", 1, .9, "high"))
    assert select_cut_points(music, spans, .35, .8)[1].time == 1


def test_final_shot_respects_minimum_cut_as_well_as_final_reserve():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=10, bpm=60, best_end=10,
                          beats=[BeatPoint(time=i) for i in [0, 3, 6, 9, 10]])
    points = select_cut_points(music, (PacingSpan(0, 10, "high", 1, .9, "high"),), 2, .8)
    assert [point.time for point in points] == [0, 3, 6, 10]






def test_auto_selector_respects_variable_spacing_and_final_reserve():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=20, bpm=180, best_start=10.1, best_end=14.2,
        beats=[BeatPoint(time=t) for t in [10.2, 10.4, 10.7, 11.1, 11.5, 12.0, 12.2, 12.6, 13, 13.6, 14]])
    points = select_cut_points(music, (PacingSpan(10.1, 14.2, "high", 1, .9, "high"),), .35, .8)
    assert points[0].time == 10.1 and points[-1].time == 14.2
    assert all(b.time - a.time >= .35 - 1e-9 for a, b in zip(points, points[1:]))
    assert points[-1].time - points[-2].time >= .8 - 1e-9
    assert all(point in music.beats for point in points[1:-1])


def test_auto_selector_rejects_incomplete_activity_spans():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=10, bpm=60, best_end=10)
    with pytest.raises(ValueError, match="cover"):
        select_cut_points(music, (PacingSpan(1, 10, "steady", 2, .5, "test"),), .35, .8)


def test_auto_selector_rejects_tiny_coverage_gaps():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=10, bpm=60, best_end=10)
    with pytest.raises(ValueError, match="cover"):
        select_cut_points(music, (PacingSpan(1e-8, 10, "steady", 2, .5, "test"),), .35, .8)


def test_one_detected_beat_does_not_create_a_rhythmic_grid():
    from clipflow.music.pacing import select_cut_points
    music = MusicAnalysis(file_path="fake", duration=10, bpm=60, best_end=10,
                          beats=[BeatPoint(time=5)])
    points = select_cut_points(music, (PacingSpan(0, 10, "high", 1, .9, "test"),), .35, .8)
    assert [point.time for point in points] == [0, 10]




