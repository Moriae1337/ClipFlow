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
    from clipflow.dialogue.preparation.phrases import DialoguePhrasePolicy
    from clipflow.dialogue.models import DialoguePhraseSpan
    from clipflow.dialogue.preparation import phrases as legacy

    assert legacy.DialoguePhrasePolicy is DialoguePhrasePolicy
    assert legacy.DialoguePhraseSpan is DialoguePhraseSpan
