"""Shot speech labels come from transcript spans, with the played lines exempt."""

from clipflow.dialogue.story.source_speech import source_speech_fraction


def test_quiet_full_and_partial_shots():
    speech = [(10.0, 12.0), (11.5, 14.0)]
    assert source_speech_fraction(0.0, 5.0, speech) == 0.0
    assert source_speech_fraction(10.5, 13.5, speech) == 1.0
    assert source_speech_fraction(9.0, 11.0, speech) == 0.5


def test_played_line_counts_as_quiet_for_a_sync_shot():
    speech = [(20.0, 24.0)]
    assert source_speech_fraction(20.0, 24.0, speech, exempt=[(20.0, 24.0)]) == 0.0
    assert source_speech_fraction(20.0, 24.0, speech, exempt=[(20.0, 22.0)]) == 0.5


def test_empty_shot_is_quiet():
    assert source_speech_fraction(3.0, 3.0, [(0.0, 9.0)]) == 0.0
