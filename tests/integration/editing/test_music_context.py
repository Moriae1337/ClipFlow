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
