"""Check dialogue placement and audio selection."""

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.editing.dialogue import line_placement

pytestmark = pytest.mark.core


def test_negative_offset():
    clips = [dict(timeline_start=5, timeline_end=6), dict(timeline_start=6, timeline_end=7)]
    analysis = SpeechAnalysis(file_path="v", duration=10, segments=[])
    spans = line_placement.line_spans(analysis, [dict(source=[.5, 1], at_clip=1, offset=-.25, gain=.6, duck_db=0)])
    picture = [clip.copy() for clip in clips]
    voices = line_placement.place_lines(clips, spans)
    assert clips == picture
    assert voices == [dict(spans[0], at_music=5.75, at=5.75, at_clip=0)]


def test_invalid_audio_options(subtests):
    analysis = SpeechAnalysis(file_path="v", duration=3, segments=[])
    for params in (
        dict(duck_db=1),
        dict(unknown=1),
        dict(offset=.1),
        dict(source=[0, 2], segments=[0]),
        dict(source=[0, 8]),
    ):
        with subtests.test(params=params), pytest.raises(ValueError, match="line 0"):
            line_placement.line_spans(analysis, [dict({"source": [0, 1], "at_music": 2}, **params)])
