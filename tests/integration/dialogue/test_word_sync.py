"""Place one source word at a cue on the song clock without retiming the image."""

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.editing.cut import cut_report
from clipflow.editing.dialogue import line_placement
from clipflow.editing.dialogue.dialogue_timing import caption_words


@pytest.fixture
def speech():
    return SpeechAnalysis(file_path="example.mkv", duration=12, segments=[dict(
        text="Keep it open", start=4, end=5.6, words=[
            dict(word="Keep", start=4, end=4.3), dict(word="it", start=4.4, end=4.6),
            dict(word="open", start=5, end=5.6),
        ],
    )])


def selection(**updates):
    request = dict(segments=[0], word_range=[1, 3], padding=[.1, .2], transcript_id="pinned",
                   word_sync=dict(segment=0, index=2, at_music=12.237))
    return {**request, **updates}


def test_word_lands_at_cue_across_a_cut_with_padding(speech):
    clips = [dict(timeline_start=10, timeline_end=12), dict(timeline_start=12, timeline_end=14)]
    lines = [selection()]
    spans = line_placement.line_spans(speech, lines)
    picture, voices, problems = line_placement.place_lines(clips, spans, [None, None])
    assert not problems and picture == clips
    voice, = cut_report.list_voices(voices)
    assert voice["at_clip"] == 0 and voice["song_start"] == pytest.approx(11.537)
    assert voice["song_end"] == pytest.approx(13.037)
    assert "at" not in voice and "duration" not in voice
    assert voice["word_sync"]["predicted_song_time"] == 12.237
    evidence, = caption_words(speech, lines, voices, 10, 14)
    assert [w["word"] for w in evidence["words"]] == ["it", "open"]
    assert evidence["words"][1]["preview_start"] == 2.237


@pytest.mark.parametrize("target", [10.1])
def test_no_silent_trimming(speech, target):
    lines = [selection(word_sync=dict(segment=0, index=2, at_music=target))]
    with pytest.raises(ValueError, match="would trim"):
        line_placement.place_lines([dict(timeline_start=10, timeline_end=14)],
                              line_placement.line_spans(speech, lines), [None])
