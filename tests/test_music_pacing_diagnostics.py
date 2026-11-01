"""Offline music reports preserve clocks and explain their limited scope."""

import json

import pytest

from clipflow.contracts.music import BeatPoint, MusicAnalysis


def diagnostic_module():
    from scripts import inspect_music_pacing
    return inspect_music_pacing


def test_report_writes_evidence_and_svg_without_audio(tmp_path):
    from clipflow.music.models import ActivitySample, MusicActivity, PreparedMusic
    diagnostic = diagnostic_module()
    music = MusicAnalysis(file_path="not-read.wav", duration=10, bpm=60, best_start=2, best_end=8,
        beats=[BeatPoint(time=i) for i in range(10)])
    activity = MusicActivity(tuple(ActivitySample(i, i + 1, -20, -30, .5, 1) for i in range(10)), True, "ok")
    result = diagnostic.write_diagnostic(PreparedMusic(music, activity), tmp_path, audio=False)
    report = json.loads((tmp_path / "activity.json").read_text(encoding="utf-8"))
    assert report == result
    assert report["music_window"] == {"source_start": 2, "source_end": 8, "duration": 6}
    assert report["audio"]["status"] == "disabled"
    assert not {"policy_version", "scores", "raw_scores", "spans", "settings"} & report.keys()
    assert report["activity"]["samples"][0]["energy_db"] == -20
    assert report["provenance"] == "offline activity diagnostic; no edit plan or model requests"
    assert (tmp_path / "activity.svg").is_file()
    assert 'activity.svg' in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_explicit_window_uses_source_clock_and_rejects_outside_audio():
    diagnostic = diagnostic_module()
    music = MusicAnalysis(file_path="fake", duration=10, bpm=60, best_end=10)
    result = diagnostic.select_diagnostic_window(music, start=3, duration=5)
    assert (result.best_start, result.best_end) == (3, 8)
    assert music.best_start == 0
    for start, duration in [(-1, 4), (8, 4), (10, 1), (0, 0), (float("nan"), 3)]:
        with pytest.raises(ValueError):
            diagnostic.select_diagnostic_window(music, start=start, duration=duration)


def test_diagnostic_cli_reports_observations_without_a_retired_tempo_policy(tmp_path, monkeypatch, capsys):
    from clipflow.music.models import MusicActivity, PreparedMusic
    diagnostic = diagnostic_module()
    music = MusicAnalysis(file_path='local.wav', duration=2, bpm=60, best_end=2)
    prepared = PreparedMusic(music, MusicActivity((), False, 'missing'))
    monkeypatch.setattr(diagnostic, 'analyze_music_with_activity', lambda *a, **k: prepared)
    monkeypatch.setattr(diagnostic.sys, 'argv', ['inspect_music_pacing', '--audio', 'local.wav',
                                              '--output', str(tmp_path), '--no-audio'])
    assert diagnostic.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary['quality'] == 'missing'
    assert 'spans' not in summary


def test_missing_ffmpeg_keeps_report_and_visual(tmp_path, monkeypatch):
    from clipflow.music.models import ActivitySample, MusicActivity, PreparedMusic
    diagnostic = diagnostic_module()
    monkeypatch.setattr(diagnostic.shutil, "which", lambda name: None)
    music = MusicAnalysis(file_path="not-read.wav", duration=2, bpm=60, best_end=2)
    prepared = PreparedMusic(music, MusicActivity((ActivitySample(0, 2, -180, -180, 0, 0),), False, "silent"))
    report = diagnostic.write_diagnostic(prepared, tmp_path)
    assert report["audio"]["status"] == "skipped"
    assert report["audio"]["reason"] == "ffmpeg_unavailable"
    assert (tmp_path / "activity.json").is_file() and (tmp_path / "activity.svg").is_file()


@pytest.mark.parametrize("filename", ["activity.json", "activity.svg", "index.html", "activity-changes.mp3"])
def test_all_diagnostic_outputs_protect_music_source(tmp_path, filename):
    from clipflow.music.models import MusicActivity, PreparedMusic
    diagnostic = diagnostic_module()
    source = tmp_path / filename
    source.write_bytes(b"original source bytes")
    music = MusicAnalysis(file_path=str(source), duration=2, bpm=60, best_end=2)
    prepared = PreparedMusic(music, MusicActivity((), False, "empty_features"))
    with pytest.raises(ValueError, match="overwrite"):
        diagnostic.write_diagnostic(prepared, tmp_path, audio=False)
    assert source.read_bytes() == b"original source bytes"
