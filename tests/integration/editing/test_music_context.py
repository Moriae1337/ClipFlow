"""Offline checks of song-clock evidence and cue selection."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.sound.sfx import sound_cues
from clipflow.source.music.music_cues import select_context

RATE = sound_cues.RATE


@pytest.fixture
def step(monkeypatch):
    pcm = np.zeros((5 * RATE, 2), dtype=np.float32)

    def decode(path, offset, duration):
        return pcm[round(offset * RATE):round((offset + duration) * RATE)]

    monkeypatch.setattr(sound_cues, "decode_excerpt", decode)
    return pcm


def inspect(start, end, **kwargs):
    return sound_cues.music_cues(SimpleNamespace(audio=lambda x: x), "step.wav", start, end, **kwargs)


@pytest.mark.parametrize("shift, adaptive", [
    (0, True),
])
def test_zoom_preserves_sample_across_201_requests(step, adaptive, shift):
    sample = (2000 + shift) * 48
    step[sample:] = 0.1
    for j in range(201):
        result = inspect((1800 + shift + j) / 1000, 3.1, adaptive=adaptive, view="context")
        assert [a["sample"] for a in result["attacks"]] == [sample]
        assert [a["sample"] for a in result["drops"]] == [sample]
    left = inspect(1, sample / RATE, view="context")
    assert left["attacks"] == left["drops"] == []


def test_default_includes_context_at_the_left_boundary(step):
    step[2 * RATE:] = 0.1
    result = inspect(2, 4)
    assert result == inspect(2, 4, view="context")
    assert [a["sample"] for a in result["attacks"]] == [2 * RATE]
    with pytest.raises(ValueError, match="context or summary"):
        inspect(2, 4, view="legacy")
    for bounds in [(-1, 3), (0, 121), (1, 1)]:
        with pytest.raises(ValueError, match="120"):
            inspect(*bounds, view="context")


def test_shifted_decode_origin_preserves_half_open_boundary(step):
    sample = 4 * RATE + 336
    step[sample:] = 0.1
    boundary = sample / RATE
    left = inspect(3, boundary, view="context")
    right = inspect(boundary, 5, view="context")
    assert not left["context"]["file_start"] and not right["context"]["file_start"]
    assert left["attacks"] == []
    assert [row["sample"] for row in right["attacks"]] == [sample]
    assert right["drops"][0]["at"] == boundary


def test_file_edges_do_not_supply_missing_evidence(step):
    step[:RATE] = 0.2
    step[-RATE // 5:] = 0.2
    result = inspect(0, 6, view="context")
    assert result["context"]["file_start"] and result["context"]["short_decode"]
    assert result["decoded_end"] == 5
    assert [a["at"] for a in result["attacks"]] == [4.8]
    assert not result["attacks"][0]["support"] and not result["drops"]
    pause = inspect(2, 3, view="context")["pauses"][0]
    assert pause["start"] == 1 and pause["crosses_start"] and pause["crosses_end"]
    with pytest.raises(ValueError, match="No complete"):
        inspect(5.1, 6, view="context")


def test_rank_and_limit_follow_range_selection(step):
    rows = [dict(at=i / 10, score=20 - i) for i in range(1, 20)]
    raw = dict(attacks=[], pauses=[], drops=rows)
    selected = select_context(raw, step, 0, RATE, 1.2, 2)
    assert selected["drops"][0]["at"] == 1.2
    assert selected["drops"][0]["relative_strength"] == 1
    assert len(selected["drops"]) == 8
    assert select_context(raw, step, 0, RATE, 0, 2)["context"]["omitted_drops"] == 9


def test_level_preserving_switch_and_return_survive_opposite_channel_phase(step):
    rng = np.random.default_rng(20261215)
    noise = rng.choice([-0.1, 0.1], len(step))
    low = np.repeat(noise[::120], 120)
    step[:, 0] = low
    step[2 * RATE:3 * RATE, 0] = noise[2 * RATE:3 * RATE]
    step[:, 1] = -step[:, 0]
    assert not inspect(0, 5)["attacks"]
    result = inspect(0, 5, view="context", window_seconds=1)
    assert [(row["kind"], row["at"]) for row in result["changes"]] == [("band_switch", 2), ("band_switch", 3)]
    entry, leave = result["changes"]
    assert entry["before_bands"][0] > entry["after_bands"][0]
    assert leave["before_bands"][0] < leave["after_bands"][0]
    focus, alternative = result["windows"]["options"]
    assert focus["start"] + 0.5 in (2, 3)
    assert alternative["end"] <= focus["start"] or alternative["start"] >= focus["end"]
    assert result["context"]["vocal_activity"] == "unknown"


def test_detail_keeps_close_pair_and_recovery(step):
    step[96000:96960] = 0.1
    step[99840:100800] = 0.09
    result = inspect(0, 5, view="context")
    assert len(result["attacks"]) == 1
    rises = [c for c in result["changes"] if c["kind"] == "rise"]
    assert [row["at"] for row in rises] == [2, 2.08]
    assert rises[0]["return_at"] == 2.02
    assert rises[0]["peak_frame_start_s"] == 2
    assert any(c["kind"] == "fall" for c in result["changes"])
    compact = inspect(0, 5, view="summary")
    assert compact["changes"][0]["alternative_at"] == 2.08
    assert not inspect(0, 5, view="summary", window_seconds=6)["windows"]["options"]


@pytest.mark.parametrize("tolerance,offset,ambiguous", [(20, None, False)])
def test_pulse_joins_only_unique_in_range_measurements(step, tolerance, offset, ambiguous):
    step[2 * RATE:] = 0.1
    calls = []

    def read(audio, start, end):
        calls.append((audio, start, end))
        return dict(beats=[[1.96], [2.08]], onsets=[[2.01]], activity=dict(track_reason="ok"))

    inspect(1, 3, view="summary", song_reader=read)
    assert not calls
    r = inspect(1, 3, view="summary", song_reader=read, pulse_tolerance_ms=tolerance)
    assert calls == [("step.wav", 1, 3)]
    assert r["pulse"]["rows"] == [[2, offset, -10, ambiguous, False]]
    assert r["pulse"]["matched_beats"] == int(offset is not None)


def test_pulse_does_not_assign_one_beat_to_two_attacks():
    from clipflow.source.music.music_cues import pulse_evidence

    song = dict(beats=[[2.05]], onsets=[], activity=dict(track_reason="insufficient_beats"))
    result = pulse_evidence([dict(at=2), dict(at=2.1)], song, 80)
    assert result["matched_beats"] == 0 and result["median_interval_s"] is None
    assert all(row[3] and row[1] is None for row in result["rows"])


def test_short_zoom_and_wide_query_see_same_recovery(step):
    step[2 * RATE:round(3.6 * RATE)] = 0.2
    for end in (2.1, 5):
        rise = inspect(1, end, view="summary")["changes"][0]
        assert rise["return_at"] == rise["recovery_checked_until"] == 3.6
    window = inspect(0, 5, view="summary", window_seconds=2)["windows"]["options"][0]
    assert window["end"] == 3.6 and not window["cuts_recovery"]


def test_window_includes_the_measured_rise_and_flags_an_impossible_fit(step):
    step[:] = 0.01
    step[RATE:3 * RATE] = np.repeat(np.linspace(0.01, 0.09, 100), 960)[:, None]
    step[3 * RATE:round(3.8 * RATE)] = 0.25
    result = inspect(0, 5, view="summary", window_seconds=3)
    window = result["windows"]["options"][0]
    assert window["start"] <= result["changes"][0]["rise_start"] == 1.02
    assert not window["cuts_preparation"] and not window["cuts_recovery"]
    short = inspect(0, 5, view="summary", window_seconds=1)["windows"]["options"][0]
    assert short["cuts_preparation"] and short["cuts_recovery"]
    assert short["start"] <= short["change_at"] < short["end"]


@pytest.mark.parametrize("direction", [-1])
def test_continuous_change_is_an_interval_without_an_invented_hit(step, direction):
    values = np.r_[np.zeros(50), np.linspace(0, 0.2, 101), np.full(99, 0.2)]
    if direction < 0:
        values = 0.2 - values
    step[:] = np.repeat(values, 960)[:, None]
    report = inspect(0, 5, view="summary", window_seconds=2.5)
    assert report["attacks"] == report["changes"] == []
    trend, = report["level_trends"]
    assert [trend["start"], trend["end"]] == [1, 3]
    assert trend["delta"] == pytest.approx(direction * 0.2)
    window = report["windows"]["options"][0]
    assert window["basis"] == "level_trend" and "change_at" not in window
    assert window["start"] <= 1 and window["end"] >= 3


def test_vocal_cache_must_match_audio_and_workspace(tmp_path):
    from clipflow.core.workspace import Workspace

    ws = Workspace(tmp_path)
    (tmp_path / "x.wav").write_bytes(b"fixture")
    (tmp_path / "bad.json").write_text('{"identity":{"content_sha256":"different"}}')
    for path, message in [("bad.json", "different audio"), ("../bad.json", "workspace")]:
        with pytest.raises(ValueError, match=message):
            sound_cues.music_cues(ws, "x.wav", 0, 4, view="summary", music_interpretation_path=path)
