import json

from clipflow.application.editing.preflight import outline_walks_list


def scenes(count):
    return [dict(shot_id=f"s{i}") for i in range(count)]


def chapters(*needs):
    return [dict(needs=[dict(purpose=f"need {k}", supporting_shot_ids=[f"s{i}" for i in need])
                        for k, need in enumerate(needs)])]


def test_citing_the_list_from_its_top_is_sent_back():
    # Live 583d ch1: scenes 0..14 of 53, one per need, in list order.
    assert outline_walks_list(chapters(*[[i] for i in range(15)]), scenes(53))
    # Live 583d ch0: pairs from the top with three skips.
    pairs = [[0, 1], [2, 3], [4, 6], [7, 8, 9], [10, 11], [12, 13], [14, 15], [16, 17], [20, 21], [22, 23]]
    assert outline_walks_list(chapters(*pairs), scenes(37))


def test_a_chosen_outline_passes_even_in_story_order():
    chosen = [[3], [9, 10], [17], [18], [26], [31, 33], [40], [52]]
    assert outline_walks_list(chapters(*chosen), scenes(58)) == []
    # A run of neighbours later in the list is a fight beat, not a walk from the top.
    assert outline_walks_list(chapters(*[[i] for i in range(30, 40)]), scenes(58)) == []
    assert outline_walks_list(chapters([0], [1], [2]), scenes(10)) == []  # too short to judge
    # A short scope used whole, in order (6616: 10 of 10 scenes), is not a walk that stopped at the top.
    assert outline_walks_list(chapters(*[[i] for i in range(10)]), scenes(10)) == []


def test_the_music_outline_check_reads_short_aliases_and_skips_unready_answers():
    import pytest

    from clipflow.application.editing.planning import _walk_check

    sent = [dict(shot_id=f"s{i + 1}") for i in range(40)]
    walk = dict(status="ready", chapters=[dict(needs=[dict(supporting_shot_ids=[f"s{i + 1}"]) for i in range(10)])])
    with pytest.raises(ValueError, match="one after another"):
        _walk_check(json.dumps(walk), sent)
    _walk_check(json.dumps(dict(walk, status="insufficient_context")), sent)


def test_a_need_on_a_mostly_talking_shot_no_line_owns_is_sent_back():
    from clipflow.application.editing.preflight import silent_talkers

    sent = [dict(shot_id="s0", source_speech=0.87, own_scene_of=[]),
            dict(shot_id="s1", source_speech=0.9, own_scene_of=["cue_128"]),
            dict(shot_id="s2", source_speech=0.1, own_scene_of=[]),
            dict(shot_id="s3", source_speech=0.4, own_scene_of=[])]
    problems = silent_talkers(chapters([2], [0], [1], [3]), sent)
    # Live 879b: only need 1 talks with no line of its own; a line's own scene and quiet shots pass.
    assert len(problems) == 1 and "Needs 1 (" in problems[0]
    assert silent_talkers(chapters([2], [1], [3]), sent) == []
