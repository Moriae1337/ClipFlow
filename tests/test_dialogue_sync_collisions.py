"""Lines open on their own original moment, and no other mouth talks under them."""


def test_sync_span_follows_the_original_across_its_cuts():
    from clipflow.dialogue.story.source_sync import sync_span

    # Live 96d7af19: the voice starts at 214.82 on the shot before the longest one.
    shots = [(208.17, 215.28), (215.28, 222.49), (222.49, 228.6)]
    assert sync_span(214.82, 217.0, shots) == (208.17, 222.49)
    assert sync_span(214.82, 215.0, shots) == (208.17, 215.28)
    assert sync_span(300.0, 301.0, shots) is None


def test_a_talking_clip_under_a_voice_is_reported_but_a_synced_opening_is_not():
    from clipflow.application.editing.dialogue_timing import talking_under_voice

    timing = dict(
        voices=[dict(timeline_start=10.0, timeline_end=14.0)],
        slots=[dict(kind="sync"), dict(kind="part"), dict(kind="part")],
        placements=[
            dict(timeline_start=9.8, timeline_end=11.0, source_start=99.8, source_end=101.0),
            dict(timeline_start=11.0, timeline_end=13.0, source_start=50.0, source_end=52.0),
            dict(timeline_start=13.0, timeline_end=16.0, source_start=70.0, source_end=73.0),
        ],
    )
    speech = [(99.0, 104.0), (50.0, 51.5)]
    assert talking_under_voice(timing, speech) == [0]


def test_spoken_spans_skip_broken_segments_and_pauses_between_words():
    from clipflow.application.editing.dialogue_timing import spoken_spans

    word = lambda w, s, e: dict(word=w, start=s, end=e, probability=0.9)
    transcript = dict(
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


def test_a_line_s_own_scene_is_its_overlapping_shots_and_one_neighbour_each_side():
    from clipflow.application.editing.dialogue_timing import own_scene

    # Live 47800a53: the line at 26-33 s got no shot from its own scene.
    scenes = [dict(shot_id=str(i), source_start=a, source_end=b)
              for i, (a, b) in enumerate([(0, 10), (10, 20), (20, 27), (27, 31), (31, 36), (36, 40), (40, 50)])]
    assert own_scene(scenes, dict(source_start=26.06, source_end=33.34)) == ["1", "2", "3", "4", "5"]
    assert own_scene(scenes[1:], dict(source_start=2, source_end=3)) == []
