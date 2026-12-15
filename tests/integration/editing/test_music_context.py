"""Offline checks of optional song-clock evidence and the original cue response."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.application.editing import cues
from clipflow.music.cues import select_context

RATE = cues.RATE


@pytest.fixture
def step(monkeypatch):
    pcm = np.zeros((5 * RATE, 2), dtype=np.float32)

    def decode(path, offset, duration):
        return pcm[round(offset * RATE):round((offset + duration) * RATE)]

    monkeypatch.setattr(cues, "_decode", decode)
    return pcm


def inspect(start, end, **kwargs):
    return cues.music_cues(SimpleNamespace(audio=lambda x: x), "step.wav", start, end, **kwargs)


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("shift", [0, 7, 13])
def test_zoom_preserves_sample_across_201_requests(step, adaptive, shift):
    sample = (2000 + shift) * 48
    step[sample:] = 0.1
    for j in range(201):
        result = inspect((1800 + shift + j) / 1000, 3.1, adaptive=adaptive, view="context")
        assert [a["sample"] for a in result["attacks"]] == [sample]
        assert [a["sample"] for a in result["drops"]] == [sample]
    left = inspect(1, sample / RATE, view="context")
    assert left["attacks"] == left["drops"] == []


def test_default_preserves_old_response_and_validation(step):
    step[2 * RATE:] = 0.1
    assert inspect(2, 4) == cues._events(step[2 * RATE:4 * RATE], 2)
    assert inspect(2, 4)["attacks"] == []
    for bounds in [(-1, 3), (0, 121), (1, 1)]:
        with pytest.raises(ValueError, match="120"):
            inspect(*bounds, view="context")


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


@pytest.mark.parametrize("kind", ["steady", "low", "gain", "silence", "near_zero"])
def test_switch_rejects_control_backgrounds(step, kind):
    rng = np.random.default_rng(20261215)
    if kind != "silence":
        step[:] = rng.choice([-0.1, 0.1], step.shape)
    if kind == "low":
        step[:] = np.repeat(step[::120], 120, axis=0)
    if kind == "gain":
        step[:2 * RATE] *= 0.05
    if kind == "near_zero":
        step[:2 * RATE] = np.repeat(step[:2 * RATE:120], 120, axis=0)
        step *= 1e-5
    result = inspect(0, 5, view="summary", window_seconds=1)
    assert all(c["kind"] != "band_switch" for c in result["changes"])
    if kind in ("silence", "near_zero"):
        assert not result["windows"]["options"]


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
    assert not inspect(0, 5, view="summary", window_seconds=6)["windows"]["options"]


@pytest.mark.parametrize("tolerance,offset,ambiguous", [(20, None, False), (40, 40, False), (80, None, True)])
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
    from clipflow.music.cues import pulse_evidence

    song = dict(beats=[[2.05]], onsets=[], activity=dict(track_reason="insufficient_beats"))
    result = pulse_evidence([dict(at=2), dict(at=2.1)], song, 80)
    assert result["matched_beats"] == 0 and result["median_interval_s"] is None
    assert all(row[3] and row[1] is None for row in result["rows"])
