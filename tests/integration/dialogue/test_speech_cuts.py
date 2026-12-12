"""Placed voice words become soft cut preferences on the music clock."""

import pytest

from clipflow.dialogue.story.speech_cuts import speech_cut_preferences


def test_word_cores_are_penalised_and_boundaries_get_bonuses_on_the_music_clock():
    voices = [dict(cue_id="a", source_start=100.0, timeline_start=10.0)]
    words = {"a": [(100.0, 100.5, " Hello"), (100.5, 101.0, " there."), (101.3, 101.8, " Next")]}
    avoid, preferred = speech_cut_preferences(voices, words)
    assert avoid == [
        pytest.approx((10.04, 10.46, 0.5)),
        pytest.approx((10.54, 10.96, 0.5)),
        pytest.approx((11.34, 11.76, 0.5)),
    ]
    # A continuous word join stays a neutral candidate; a sentence end earns the larger bonus.
    assert preferred == {10.5: 0.0, 11.15: 0.25}


def test_pause_bonus_and_missing_words():
    voices = [dict(cue_id="a", source_start=0.0, timeline_start=5.0), dict(cue_id="b", source_start=0.0, timeline_start=9.0)]
    avoid, preferred = speech_cut_preferences(voices, {"a": [(0.0, 0.4, "wait"), (0.6, 1.0, "here")]})
    assert preferred == {5.5: 0.15}
    assert len(avoid) == 2
