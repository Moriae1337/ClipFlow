"""Place one source word at a cue on the song clock without retiming the image."""

import pytest

from clipflow.application.editing import agent_cut
from clipflow.application.editing.caption_words import caption_words
from clipflow.contracts.speech import SpeechAnalysis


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
    spans = agent_cut.line_spans(speech, lines)
    picture, voices, problems = agent_cut.place_lines(clips, spans, [None, None])
    assert not problems and picture == clips
    voice, = agent_cut.list_voices(voices)
    assert voice["at_clip"] == 0 and voice["song_start"] == pytest.approx(11.537)
    assert voice["word_sync"]["predicted_song_time"] == 12.237
    evidence, = caption_words(speech, lines, voices, 10, 14)
    assert [w["word"] for w in evidence["words"]] == ["it", "open"]
    assert evidence["words"][1]["preview_start"] == 2.237


def test_reviewed_syllable_and_delay_rounding(speech):
    line = selection(word_sync=dict(segment=0, index=2, at_music=12.2374, source_time=5.1))
    span, = agent_cut.line_spans(speech, [line])
    _, voices, _ = agent_cut.place_lines([dict(timeline_start=10, timeline_end=14)], [span], [None])
    sync = voices[0]["word_sync"]
    assert sync["basis"] == "source_time" and sync["predicted_song_time"] == 12.237
    assert sync["delay_error_ms"] == -.4


@pytest.mark.parametrize("updates", [
    dict(at_clip=0), dict(offset=0), dict(at_music=0), dict(source=[4, 6]), dict(transcript_id=None),
    dict(word_sync=None), dict(word_sync=dict(segment=0, index=0, at_music=12)),
    dict(word_sync=dict(segment=0, index=True, at_music=12)),
    dict(word_sync=dict(segment=1, index=2, at_music=12)),
    dict(word_sync=dict(segment=0, index=2, at_music=float("nan"))),
    dict(word_sync=dict(segment=0, index=2, at_music=12, source_time=5.6)),
])
def test_invalid_or_ambiguous_anchor_is_rejected(speech, updates):
    with pytest.raises(ValueError, match="word_sync"):
        agent_cut.line_spans(speech, [selection(**updates)])


@pytest.mark.parametrize("target", [10.1, 13.9])
def test_no_silent_trimming(speech, target):
    lines = [selection(word_sync=dict(segment=0, index=2, at_music=target))]
    with pytest.raises(ValueError, match="would trim"):
        agent_cut.place_lines([dict(timeline_start=10, timeline_end=14)],
                              agent_cut.line_spans(speech, lines), [None])
