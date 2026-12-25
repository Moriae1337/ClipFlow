"""Selected chapter assemblies compile to music clocks without losing the ending."""


import pytest

from clipflow.core.contracts.sound.music import BeatPoint, MusicAnalysis
from tests.helpers.catalog_fixtures import library as library


def test_forty_seconds_preserves_twenty_shots_and_four_chapters():
    from clipflow.editing.cut.sequence_timing import time_ordered_sequence
    music=MusicAnalysis(file_path="song.mp3",duration=60,bpm=120,best_start=10,best_end=50,
        beats=[BeatPoint(time=10+i*.5) for i in range(81)])
    r=time_ordered_sequence(music,[[(i*3,i*3+2.2)] for i in range(20)],duration=40,
        fixed_start=10,chapter_indices=[i//5 for i in range(20)],chapter_durations=[10,10,10,10])
    assert len(r["placements"])==20 and len(r["chapters"])==4
    assert r["boundaries"][0]==10 and r["boundaries"][-1]==50
    assert [c["actual_duration"] for c in r["chapters"]]==pytest.approx([10]*4)
    assert r["chapters"][-1]["part_indices"]==list(range(15,20))
