"""Word timestamps belong to the chosen voice placement and catalog revision."""


import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
from clipflow.editing.dialogue import line_placement
from clipflow.editing.dialogue.dialogue_timing import caption_words


def segment(*words, probability=1):
    return SpeechSegment(text=" ".join(w[0] for w in words) or "missing", start=0, end=140,
                         words=[WordTimestamp(word=w, start=a, end=b, probability=probability)
                                for w, a, b in words])


def speech(*segments):
    return SpeechAnalysis(file_path="v.mp4", duration=150, segments=list(segments))


def test_joined_segments_follow_delayed_voice_with_preroll_and_zero_length_word():
    transcript = speech(*[segment() for _ in range(15)], segment(("Three", 126.06, 126.5)),
                        segment(("My", 128.06, 128.38), ("kid", 128.38, 128.64), ("I", 129, 129)))
    voice = dict(line=0, at=13.565170068, source_start=125.94, source_end=130.46)
    result, = caption_words(transcript, [dict(segments=[15, 16])], [voice], 6.75, 27.85)
    first, _, kid, broken = result["words"]
    assert first["preview_start"] == 6.935
    assert kid == dict(segment=16, index=1, word="kid", source_start=128.38, source_end=128.64,
                       preview_start=9.255, preview_end=9.515, warnings=[])
    assert broken["preview_start"] == broken["preview_end"]
    assert "zero_duration" in broken["warnings"]


def test_report_missing_unreliable_clipped_and_overlapping_without_inventing_lengths():
    transcript = speech(segment(), segment((" ", 1, 1.4), ("tail", 1.7, 2.3), ("outside", 2.5, 3),
                                            probability=0.01), segment(("ok", 5, 5.1)))
    rows = caption_words(transcript, [dict(segments=[0, 1]), dict(segments=[2])],
                         [dict(line=0, at=4, source_start=1.2, source_end=3),
                          dict(line=1, at=4.3, source_start=5, source_end=5.1)], 4, 4.8)
    assert all("overlapping_voices" in row["word_warnings"] for row in rows)
    assert {"missing_words:0", "truncated_voice"} <= set(rows[0]["word_warnings"])
    blank, tail, outside = rows[0]["words"]
    assert {"empty_word", "clipped_word", "unreliable_segment"} <= set(blank["warnings"])
    assert blank["preview_start"] == 0 and tail["preview_end"] == .8
    assert outside["preview_start"] is outside["preview_end"] is None
    assert "outside_voice" in outside["warnings"]
    assert rows[1]["words"][0]["preview_start"] == .3


def test_music_anchor_boundary_and_gap():
    clips = [dict(timeline_start=3, timeline_end=4), dict(timeline_start=4, timeline_end=5)]
    line = dict(line=0, at_music=4)
    _, voices, _ = line_placement.place_lines(clips, [line], [None, None])
    assert voices == [dict(line, at=4, at_clip=1)]
    clips[1]["timeline_start"] = 4.1
    with pytest.raises(ValueError, match="at_music"):
        line_placement.place_lines(clips, [line], [None, None])
