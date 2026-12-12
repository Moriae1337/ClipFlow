"""Music character changes cut density without inventing beat timestamps."""

import json

import pytest

from clipflow.contracts.music import BeatPoint, MusicAnalysis


def music():
    return MusicAnalysis(file_path="m.mp3", duration=30, bpm=120, best_start=10,
                         best_end=22, beats=[BeatPoint(time=10 + i * .5) for i in range(25)])


def test_interpreted_pacing_changes_density_on_original_beats():
    from clipflow.planning.music_pacing import plan_music_pacing

    requests = []

    class Provider:
        def generate(self, request, repair_hint=None):
            requests.append(request)
            return json.dumps({"parts": [
                {"end": 16, "beat_stride": 4, "energy": "low", "reason": "Space for reflection"},
                {"end": 22, "beat_stride": 1, "energy": "high", "reason": "Rhythmic release"},
            ]})

    grid = plan_music_pacing(Provider(), music(), {"status": "observed", "character": "sad"},
                             "Ulquiorra", max_shot_duration=8, scene_count=40)
    times = [point.time for point in grid.points]
    assert times[0] == 10 and times[-1] == 22
    assert set(times) <= {beat.time for beat in music().beats}
    assert sum(10 < t < 16 for t in times) < sum(16 < t < 22 for t in times)
    assert requests[0].storyboard["music_interpretation"]["character"] == "sad"
    assert min(b - a for a, b in zip(times, times[1:])) >= .35
    assert times[-1] - times[-2] >= .8


def test_pacing_repairs_invalid_coverage_before_dialogue_planning():
    from clipflow.planning.music_pacing import plan_music_pacing

    hints = []

    class Provider:
        def generate(self, request, repair_hint=None):
            hints.append(repair_hint)
            return json.dumps({"parts": [{"end": 20 if repair_hint is None else 22,
                "beat_stride": 4, "energy": "low", "reason": "Hold"}]})

    grid = plan_music_pacing(Provider(), music(), {"status": "observed"}, "portrait",
                             max_shot_duration=8, scene_count=40)
    assert len(hints) == 2 and hints[0] is None and "window" in hints[1]
    assert grid.points[-1].time == 22


@pytest.mark.parametrize("stride,longest", [(32, 3), (4, 1.98)])
def test_pacing_rejects_unfillable_holds_after_one_repair(stride, longest):
    from clipflow.planning.music_pacing import plan_music_pacing

    class Provider:
        def generate(self, request, repair_hint=None):
            return json.dumps({"parts": [{"end": 22, "beat_stride": stride,
                                          "energy": "low", "reason": "Hold"}]})

    with pytest.raises(ValueError, match="source scene"):
        plan_music_pacing(Provider(), music(), {"status": "observed"}, "portrait",
                          max_shot_duration=longest, scene_count=40)


