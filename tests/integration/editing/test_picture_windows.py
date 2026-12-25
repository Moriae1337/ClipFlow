"""Compare music choices for fixed picture timing on controlled stereo arrays."""

from types import SimpleNamespace

import numpy as np
import pytest

from clipflow.sound.sfx import sound_cues


@pytest.fixture
def query(monkeypatch):
    rate = sound_cues.RATE
    samples = np.zeros((20 * rate, 2), dtype=np.float32)
    samples[round(5.02 * rate):round(5.12 * rate)] = 0.1
    samples[round(11.82 * rate):round(12.12 * rate)] = 0.2

    def decode(path, offset, seconds):
        first = round(offset * rate)
        return samples[first:first + round(seconds * rate)]

    monkeypatch.setattr(sound_cues, "decode_excerpt", decode)

    def run(picture=None, duration=17.559, start=0, end=20, view="summary"):
        return sound_cues.music_cues(SimpleNamespace(audio=lambda path: path), "control.wav", start, end,
                               view=view, window_seconds=duration, picture=picture)

    return run


def test_nonzero_origin_end_boundary_and_unavailable_evidence(query):
    picture = dict(peak=1, accents=[11.82, 11.83], line_seconds=2)
    first, missing = query(picture, 3, 10.82, 13.82)["windows"]["picture"]["candidates"]
    assert first["fits"] and first["required_start"] == 10.82
    assert first["required_end"] == 13.82 and first["line_after"]["end"] == pytest.approx(13.82)
    assert not missing["fits"] and "reason" in missing
    assert not query(picture, 3, 10.821, 15)["windows"]["picture"]["candidates"][0]["fits"]
    assert "No measured" in query(dict(peak=1), 2, 1, 4)["windows"]["picture"]["reason"]
    unknown = query(dict(peak=1, accents=[11.83]), 2)["windows"]["picture"]["candidates"][0]
    assert not unknown["fits"] and unknown["kind"] is None


def test_short_windows_separate_visual_and_sound_edges(query):
    result = query(dict(peak=0.1, preparation_start=-1, reaction_end=1, line_seconds=0.3,
                        accents=[11.82]), 0.2)["windows"]["picture"]
    assert result["cuts_preparation"] and result["cuts_reaction"]
    candidate, = result["candidates"]
    assert candidate["fits"] and candidate["cuts_sound_recovery"]
    assert candidate["line_after"] is None and "reason_line" in candidate
    assert query(dict(peak=0), 1)["windows"]["picture"]["cuts_reaction"] is None


def test_constant_speed_and_map_use_the_fixed_trim_without_double_conversion(query):
    source = dict(source_start=30, speed=1.5, peak=33, preparation_start=29, reaction_end=36, accents=[11.82])
    report = query(source, 4)["windows"]["picture"]
    assert report["peak_playback_s"] == 2 and report["cuts_preparation"] and not report["cuts_reaction"]
    assert report["candidates"][0]["required_start"] == 9.82
    curve = dict(keyframes=[dict(at=0, source=30), dict(at=1, source=33), dict(at=4, source=36)])
    mapped = query(dict(peak=33, time_map=curve, accents=[11.82]), 4)["windows"]["picture"]
    assert mapped == query(dict(peak=1, accents=[11.82]), 4)["windows"]["picture"]
    assert mapped["candidates"][0]["required_start"] == 10.82
    assert source["speed"] == 1.5 and source["source_start"] == 30


def test_second_accent_has_its_own_pause_and_voice_window(monkeypatch):
    rate = sound_cues.RATE
    rng = np.random.default_rng(21)
    samples = np.zeros((20 * rate, 2), dtype=np.float32)
    low = np.repeat(rng.choice([-0.1, 0.1], (rate // 120, 2)), 120, axis=0)
    high = rng.choice([-0.1, 0.1], (rate, 2))
    for at in (3, 12):
        samples[at * rate:(at + 1) * rate] = low
        samples[(at + 1) * rate:(at + 2) * rate] = high
    samples[5 * rate:8 * rate] = np.tile(high, (3, 1))
    monkeypatch.setattr(sound_cues, "decode_excerpt", lambda *_: samples)
    result = sound_cues.music_cues(SimpleNamespace(audio=lambda path: path), "pair.wav", 0, 20,
                             view="summary", window_seconds=5, picture=dict(peak=1, line_seconds=1.2))
    rows = result["windows"]["picture"]["candidates"]
    first, second = sorted((row for row in rows if row["kind"] == "band_switch"), key=lambda r: r["accent"])
    assert [first["required_start"], second["required_start"]] == [3, 12]
    assert not first["line_after"]["in_pause"] and first["longest_pause_after"] is None
    assert second["longest_pause_after"] == [14, 17]
    assert second["line_after"]["in_pause"] and second["line_after"]["start"] == 14
    assert second["line_after"]["end"] == 15.2 and second["line_after"]["attack_count"] == 0
    assert second["line_after"]["marked_vocal_overlap_s"] is None
    assert second["cuts_sound_preparation"] is None and second["cuts_sound_recovery"] is None
