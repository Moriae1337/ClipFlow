
import pytest

from clipflow.core.contracts.sound.music import BeatPoint, MusicAnalysis
from clipflow.editing.cut import sequence_timing, shot_timing


def song(duration=60.0):
    beats = [BeatPoint(time=t / 2) for t in range(int(duration * 2))]
    return MusicAnalysis(file_path="a.mp3", duration=duration, bpm=120, beats=beats, onsets=beats[::2],
                         best_start=0.0, best_end=15.0)


@pytest.fixture
def audio(tmp_path, monkeypatch):
    calls = []

    def analyze(path, target_window):
        calls.append(path)
        return type("Prepared", (), {"music": song()})()

    monkeypatch.setattr(shot_timing, "analyze_music_with_activity", analyze)
    path = tmp_path / "a.mp3"
    path.write_bytes(b"song")
    return path, calls


def edit_plan(start, end, music="song.mp3"):
    from clipflow.core.contracts.plan import EditPlan, TimelineClip

    clip = TimelineClip(asset_path="v.mp4", source_start=0, source_end=end - start, timeline_start=start,
                        timeline_end=end)
    return EditPlan(music_path=music, music_start=start, music_end=end, clips=[clip])


@pytest.mark.parametrize("times", [[6], [None, 9], [7, 6]])
def test_invalid_explicit_cuts_are_rejected(times):
    with pytest.raises(ValueError, match="cut_times"):
        sequence_timing._check_cut_times(times, 3, 5, 4)


def test_trimmed_safe_spans_keep_the_part_the_agent_chose():
    from clipflow.editing.cut.shot_timing import trim_safe_spans

    safe = {"0": [(10.0, 16.0)], "1": [(20.0, 22.0), (22.5, 26.0)]}
    trimmed = trim_safe_spans(safe, [dict(trim=[10.9, 15.1]), dict(trim=[21.0, 23.0])])
    assert trimmed == {"0": [(10.9, 15.1)], "1": [(21.0, 22.0), (22.5, 23.0)]}
    assert trim_safe_spans(safe, [{}, {}]) == safe and safe["0"] == [(10.0, 16.0)]
