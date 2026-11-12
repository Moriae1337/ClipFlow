"""Phrase policy checks without speech models or media processing."""

from types import SimpleNamespace

import pytest


def analysis(*segments):
    return SimpleNamespace(duration=5.0, segments=[
        SimpleNamespace(text=text, start=start, end=end, words=[])
        for text, start, end in segments
    ])


def test_phrase_alternatives_preserve_text_pauses_and_padding():
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy

    spans = DialoguePhrasePolicy().build(analysis(("Hello.", 1, 2), ("Yes!", 2.5, 3.5)))
    assert [span.indexes for span in spans] == [(0,), (0, 1), (1,)]
    assert [span.text for span in spans] == ["Hello.", "Hello. Yes!", "Yes!"]
    assert [(span.start, span.end) for span in spans] == pytest.approx([
        (0.88, 2.18), (0.88, 3.68), (2.38, 3.68),
    ])
    assert [span.confidence for span in spans] == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("gap,expected", [(0.75, [(0,), (0, 1), (1,)]), (0.76, [(0,), (1,)])])
def test_join_requires_original_pause_within_limit(gap, expected):
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy

    spans = DialoguePhrasePolicy().build(analysis(("Hello.", 1, 2), ("Yes!", 2 + gap, 3 + gap)))
    assert [span.indexes for span in spans] == expected


def test_incomplete_lines_and_overlong_options_are_excluded():
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy

    assert DialoguePhrasePolicy().build(analysis(("Wait...", 1, 2))) == []
    spans = DialoguePhrasePolicy(max_duration=2).build(analysis(("Hello.", 1, 2), ("Yes!", 2.5, 3.5)))
    assert [span.indexes for span in spans] == [(0,), (1,)]


def test_legacy_phrase_imports_share_authoritative_definitions():
    from clipflow.dialogue.models import DialoguePhraseSpan
    from clipflow.dialogue.preparation import phrases as legacy
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy

    assert legacy.DialoguePhrasePolicy is DialoguePhrasePolicy
    assert legacy.DialoguePhraseSpan is DialoguePhraseSpan


def test_split_segment_words_separates_sentences_without_overlapping_padding():
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.preparation.phrases import split_segment_words

    transcript = SpeechAnalysis(
        file_path="source.mp4",
        duration=10.0,
        segments=[
            SpeechSegment(
                text="Wait. I didn't cut you.",
                start=1.0,
                end=4.0,
                words=[
                    WordTimestamp(word="Wait.", start=1.1, end=1.4, probability=0.8),
                    WordTimestamp(word="I", start=1.5, end=1.7, probability=0.9),
                    WordTimestamp(word="didn't", start=1.7, end=2.0, probability=0.9),
                    WordTimestamp(word="cut", start=2.0, end=2.3, probability=0.9),
                    WordTimestamp(word="you.", start=2.3, end=2.7, probability=0.9),
                ],
            ),
        ],
    )

    spans = split_segment_words(transcript, 0)
    assert [span.text for span in spans] == ["Wait.", "I didn't cut you."]
    assert [span.indexes for span in spans] == [(0,), (0,)]
    assert [span.word_range for span in spans] == [(0, 1), (1, 5)]
    assert spans[0].start == pytest.approx(0.98)
    assert spans[0].end == pytest.approx(1.45)
    assert spans[1].start == pytest.approx(1.45)
    assert spans[1].end == pytest.approx(2.88)
    assert [span.confidence for span in spans] == [0.8, 0.9]


def test_split_segment_words_splits_long_internal_silence_and_cjk():
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.preparation.phrases import split_segment_words

    transcript = SpeechAnalysis(
        file_path="source.mp4",
        duration=12.0,
        segments=[
            SpeechSegment(
                text="First part second part.",
                start=0.5,
                end=5.5,
                words=[
                    WordTimestamp(word="First", start=0.5, end=0.9, probability=0.9),
                    WordTimestamp(word="part", start=1.0, end=1.3, probability=0.9),
                    WordTimestamp(word="second", start=3.6, end=4.0, probability=0.8),
                    WordTimestamp(word="part.", start=4.1, end=4.5, probability=0.8),
                ],
            ),
            SpeechSegment(
                text="ごめんね。約束守れなくて。",
                start=6.0,
                end=10.0,
                words=[
                    WordTimestamp(word="ごめんね。", start=6.2, end=7.0, probability=0.95),
                    WordTimestamp(word="約束", start=7.2, end=7.8, probability=0.85),
                    WordTimestamp(word="守れなくて。", start=7.8, end=9.2, probability=0.85),
                ],
            ),
        ],
    )

    # A pause inside one sentence must not yield fragments for selection.
    assert split_segment_words(transcript, 0) == []

    cjk = split_segment_words(transcript, 1)
    assert [span.text for span in cjk] == ["ごめんね。", "約束守れなくて。"]
    assert [span.word_range for span in cjk] == [(0, 1), (1, 3)]


def test_split_segment_words_keeps_only_whole_sentences_around_pauses():
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.preparation.phrases import split_segment_words

    def words(*items):
        return [WordTimestamp(word=w, start=s, end=e, probability=0.9) for w, s, e in items]

    transcript = SpeechAnalysis(
        file_path="source.mp4",
        duration=30.0,
        segments=[
            SpeechSegment(
                text="I'm not sure what's going on.",
                start=0.5,
                end=5.0,
                words=words(
                    ("I'm", 0.5, 0.8),
                    ("not", 3.1, 3.3),
                    ("sure", 3.3, 3.6),
                    ("what's", 3.6, 3.9),
                    ("going", 3.9, 4.2),
                    ("on.", 4.2, 4.6),
                ),
            ),
            SpeechSegment(
                text="There is only one path. I shall kill you.",
                start=6.0,
                end=12.0,
                words=words(
                    ("There", 6.0, 6.3),
                    ("is", 8.6, 8.8),
                    ("only", 8.8, 9.0),
                    ("one", 9.0, 9.2),
                    ("path.", 9.2, 9.6),
                    ("I", 9.9, 10.0),
                    ("shall", 10.0, 10.3),
                    ("kill", 10.3, 10.6),
                    ("you.", 10.6, 11.0),
                ),
            ),
            SpeechSegment(
                text="Wait. Go now.",
                start=14.0,
                end=19.0,
                words=words(("Wait.", 14.0, 14.5), ("Go", 17.5, 17.8), ("now.", 17.8, 18.2)),
            ),
        ],
    )

    # The negation stays attached to its subject: no unit is offered at all.
    assert split_segment_words(transcript, 0) == []

    tail = split_segment_words(transcript, 1)
    assert [(span.text, span.word_range) for span in tail] == [("I shall kill you.", (5, 9))]

    paused = split_segment_words(transcript, 2)
    assert [span.text for span in paused] == ["Wait.", "Go now."]
    assert paused[0].end <= paused[1].start


def test_split_segment_words_leaves_open_empty_or_mismatched_segments_unsplit():
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.preparation.phrases import split_segment_words

    transcript = SpeechAnalysis(
        file_path="source.mp4",
        duration=10.0,
        segments=[
            SpeechSegment(
                text="Wait... really?",
                start=1.0,
                end=2.0,
                words=[
                    WordTimestamp(word="Wait...", start=1.0, end=1.4),
                    WordTimestamp(word="really?", start=1.5, end=2.0),
                ],
            ),
            SpeechSegment(text="No word timestamps.", start=3.0, end=4.0, words=[]),
            SpeechSegment(
                text="Mismatch text.",
                start=5.0,
                end=6.0,
                words=[
                    WordTimestamp(word="Other", start=5.0, end=5.4),
                    WordTimestamp(word="words.", start=5.5, end=6.0),
                ],
            ),
        ],
    )

    assert split_segment_words(transcript, 0) == []
    assert split_segment_words(transcript, 1) == []
    assert split_segment_words(transcript, 2) == []


def test_build_retains_word_subspans_from_overlong_silent_or_partially_open_segments():
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy

    transcript = SpeechAnalysis(
        file_path="source.mp4",
        duration=15.0,
        segments=[
            SpeechSegment(
                text="Short thought. Much longer second sentence.",
                start=0.5,
                end=7.0,
                words=[
                    WordTimestamp(word="Short", start=0.5, end=0.9),
                    WordTimestamp(word="thought.", start=0.9, end=1.4),
                    WordTimestamp(word="Much", start=1.6, end=2.2),
                    WordTimestamp(word="longer", start=2.2, end=3.0),
                    WordTimestamp(word="second", start=3.0, end=4.0),
                    WordTimestamp(word="sentence.", start=4.0, end=6.5),
                ],
            ),
            SpeechSegment(
                text="Before silence. Wait...",
                start=8.0,
                end=12.5,
                words=[
                    WordTimestamp(word="Before", start=8.0, end=8.5),
                    WordTimestamp(word="silence.", start=8.5, end=9.1),
                    WordTimestamp(word="Wait...", start=11.6, end=12.4),
                ],
            ),
        ],
    )

    spans = DialoguePhrasePolicy(max_duration=2.0).build(transcript)
    assert [span.text for span in spans] == ["Short thought.", "Before silence."]
    assert [span.word_range for span in spans] == [(0, 2), (0, 2)]
