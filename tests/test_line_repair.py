from clipflow.dialogue.story.line_repair import repair_line_cuts

# The voice plays 10-12.5 on the timeline from source 110-112.5; "hello" sounds at 10.1-10.6.
VOICE = dict(cue_id="c1", source_start=110.0, source_end=112.5, timeline_start=10.0, timeline_end=12.5)
WORDS = {"c1": [(110.1, 110.6, "hello"), (110.7, 112.4, "there")]}


def timing(placements, kinds=("part", "part")):
    slots = [dict(kind=k, part_index=i) if k == "part" else dict(kind=k, cue_id="c1") for i, k in enumerate(kinds)]
    return dict(placements=placements, slots=slots, voices=[VOICE],
                boundaries=[placements[0]["timeline_start"], *(p["timeline_end"] for p in placements)])


def clip(t0, t1, s0):
    return dict(timeline_start=t0, timeline_end=t1, source_start=s0, source_end=s0 + (t1 - t0))


def test_a_cut_inside_a_word_moves_to_the_nearest_pause():
    fixed, repairs = repair_line_cuts(timing([clip(8, 10.3, 500), clip(10.3, 14, 700)]),
                                      [[(490, 520)], [(690, 720)]], WORDS, 0.5)
    assert [p["timeline_end"] for p in fixed["placements"]][0] == 10.1
    assert fixed["placements"][1]["timeline_start"] == 10.1 and fixed["placements"][1]["source_start"] == 699.8
    assert 10.1 in fixed["boundaries"] and 10.3 not in fixed["boundaries"]
    assert repairs == [dict(kind="cut_nudge", clip=1, cue_id="c1", seconds=-0.2)]


def test_a_cut_stays_when_the_shot_has_no_room():
    # The second shot's safe span starts exactly where it is used: it cannot start earlier.
    plan = timing([clip(8, 10.3, 500), clip(10.3, 14, 700)])
    fixed, repairs = repair_line_cuts(plan, [[(490, 502.35)], [(700, 720)]], WORDS, 0.5)
    assert fixed["placements"] == plan["placements"] and repairs == []


def test_own_footage_half_a_second_late_snaps_under_its_voice():
    # Source 110.5 at timeline 10.6: the lips run 0.5 s ahead of the heard words.
    fixed, repairs = repair_line_cuts(timing([clip(8, 10.65, 500), clip(10.65, 14, 111.15)]),
                                      [[(490, 520)], [(100, 130)]], WORDS, 0.5)
    shown = fixed["placements"][1]
    assert round(shown["source_start"] - shown["timeline_start"], 6) == 100.0
    assert repairs == [dict(kind="sync_snap", clip=1, cue_id="c1", seconds=-0.5)]


def test_sync_slots_are_never_moved():
    plan = timing([clip(8, 10.3, 500), clip(10.3, 14, 110.8)], kinds=("part", "sync"))
    fixed, repairs = repair_line_cuts(plan, [[(490, 520)]], WORDS, 0.5)
    assert fixed["placements"] == plan["placements"] and repairs == []


def sync_timing(placements, kinds, shot="own"):
    slots = [dict(kind="sync", cue_id="c1", shot_id=shot) if k == "sync" else dict(kind="part", part_index=n)
             for n, k in enumerate(kinds)]
    return dict(placements=placements, slots=slots, voices=[VOICE], boundaries=[])


def test_a_part_after_its_sync_continues_the_same_shot():
    from clipflow.dialogue.story.line_repair import join_own_shot_pieces

    # Live 73b64c1c: the sync showed 110-111, then the same shot rewound to 108.
    plan = sync_timing([clip(10, 11, 110), clip(11, 14, 108)], ("sync", "part"))
    fixed, joins = join_own_shot_pieces(plan, [None, [(100, 130)]], [None, "own"])
    assert fixed["placements"][1]["source_start"] == 111 and fixed["placements"][1]["source_end"] == 114
    assert joins == [dict(kind="own_shot_join", clip=1, seconds=3.0)]


def test_a_part_before_its_sync_ends_where_the_sync_starts():
    from clipflow.dialogue.story.line_repair import join_own_shot_pieces

    plan = sync_timing([clip(9.4, 10, 109), clip(10, 11, 110)], ("part", "sync"))
    fixed, _ = join_own_shot_pieces(plan, [[(100, 130)]], ["own"])
    assert fixed["placements"][0]["source_start"] == 109.4 and fixed["placements"][0]["source_end"] == 110


def test_another_shot_or_no_room_stays_as_it_was():
    from clipflow.dialogue.story.line_repair import join_own_shot_pieces

    plan = sync_timing([clip(10, 11, 110), clip(11, 14, 108)], ("sync", "part"))
    assert join_own_shot_pieces(plan, [None, [(100, 130)]], [None, "other"])[1] == []
    assert join_own_shot_pieces(plan, [None, [(100, 112)]], [None, "own"])[1] == []
