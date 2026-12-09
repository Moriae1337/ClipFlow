from types import SimpleNamespace

import pytest

from clipflow.music.phrases import bar_phase, end_candidates, snap_end


def song(accent_of, energy_of, beats=32, step=0.5):
    """Beats every ``step`` s from 0.5 s and one activity sample per beat gap."""
    times = [0.5 + i * step for i in range(beats)]
    music = SimpleNamespace(beats=[SimpleNamespace(time=t, accent_score=accent_of(i)) for i, t in enumerate(times)])
    edges = [0.0] + times + [times[-1] + step]
    activity = SimpleNamespace(samples=[SimpleNamespace(start=a, end=b, energy_db=energy_of(a))
                                        for a, b in zip(edges, edges[1:])])
    return music, activity


def test_bar_phase_finds_bars_that_start_on_a_later_beat():
    accents = [0.9 if i % 4 == 1 else 0.3 for i in range(16)]
    phase, margin = bar_phase(accents)
    assert phase == 1 and margin == pytest.approx(2 / 3)
    assert bar_phase([0.5] * 16)[1] == 0.0


def test_a_bar_start_before_a_quieter_bar_is_a_phrase_end():
    # Bars start on beats 1, 5, 9...; the music falls from -10 to -20 dB at 9.0 s (beat 17, a bar start).
    music, activity = song(lambda i: 0.9 if i % 4 == 1 else 0.3, lambda t: -10.0 if t < 9.0 else -20.0)
    ends = end_candidates(music, activity)
    assert (ends["phase"], ends["bars_known"]) == (1, True)
    assert [c["time"] for c in ends["candidates"]] == [1.0 + 2 * k for k in range(8)]
    assert [c["time"] for c in ends["candidates"] if c["kind"] == "phrase"] == [9.0]
    assert ends["candidates"][4]["drop_db"] == 10.0


def test_unsure_bars_offer_strong_beats_and_energy_falls():
    accents = [0.1 + 0.001 * i for i in range(32)]
    accents[10] = accents[20] = 0.9
    music, activity = song(lambda i: accents[i], lambda t: -10.0 if t < 9.0 else -20.0)
    ends = end_candidates(music, activity)
    assert not ends["bars_known"]
    kinds = {c["time"]: c["kind"] for c in ends["candidates"]}
    # The strongest quarter (8 of 32 beats): the two accents and the six loudest of the rest.
    assert [t for t, k in kinds.items() if k == "beat"] == [5.5, 10.5, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0]
    assert [t for t, k in kinds.items() if k == "phrase"] == [9.0]


def test_snap_end_prefers_a_phrase_then_a_bar_then_a_beat_within_reach():
    candidates = [dict(time=19.0, kind="bar", drop_db=1.0), dict(time=21.2, kind="phrase", drop_db=5.0),
                  dict(time=20.1, kind="beat", drop_db=0.0)]
    assert snap_end(20.0, candidates, earliest=10, latest=60) == (21.2, "phrase end: the music falls 5 dB after it")
    assert snap_end(20.0, candidates[:1] + candidates[2:], earliest=10, latest=60)[0] == 19.0
    assert snap_end(20.0, candidates[2:], earliest=10, latest=60)[0] == 20.1
    # The song's end and a minimum chapter length bound the move.
    assert snap_end(20.0, candidates, earliest=10, latest=21.0)[0] == 19.0
    assert snap_end(30.0, candidates, earliest=10, latest=60) == (
        30.0, "kept: no phrase end, bar or strong beat within 1.5 s")
