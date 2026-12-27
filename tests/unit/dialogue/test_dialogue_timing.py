"""Check where spoken lines start, end and collide."""

from clipflow.editing.dialogue.line_placement import quiet_part
from clipflow.source.dialogue.transcript_search import source_speech_fraction


def test_quiet_full_and_partial_shots():
    speech = [(10.0, 12.0), (11.5, 14.0)]
    assert source_speech_fraction(0.0, 5.0, speech) == 0.0
    assert source_speech_fraction(10.5, 13.5, speech) == 1.0
    assert source_speech_fraction(9.0, 11.0, speech) == 0.5
    played = [(11, 13), (10, 12)]
    assert source_speech_fraction(10, 14, speech, played) == 0.25
    assert quiet_part(10, 14, speech, played) == (10, 13)


def test_spoken_spans_skip_broken_segments_and_pauses_between_words():
    from clipflow.core.contracts.sound.speech import SpeechAnalysis
    from clipflow.editing.dialogue.dialogue_timing import spoken_spans

    def word(w, s, e):
        return dict(word=w, start=s, end=e, probability=0.9)
    transcript = SpeechAnalysis(
        file_path="s.mp4",
        duration=60,
        segments=[
            dict(text="a b", start=0.0, end=2.5, words=[word("a", 0.0, 0.5), word("b", 2.0, 2.5)]),
            # Live 91e9aba9: 21 s between two words of one segment; silence, not speech.
            dict(text="c d", start=33.7, end=55.2, words=[word("c", 33.7, 34.0), word("d", 55.0, 55.2)]),
            dict(text="e", start=60.0, end=61.0, words=[]),
        ],
    )
    assert spoken_spans(transcript) == [(0.0, 0.5), (2.0, 2.5), (60.0, 61.0)]
