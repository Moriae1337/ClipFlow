from clipflow.contracts.plan import EditPlan, TimelineClip
from clipflow.dialogue.story.line_checks import check_line

TRANSCRIPT = dict(segments=[dict(words=[
    dict(start=110.1, end=110.6, word="hello"),
    dict(start=110.7, end=112.6, word="there"),
])])
VOICE = dict(cue_id="c1", source_start=110.0, source_end=112.5, timeline_start=10.0, timeline_end=12.5)


def plan(*clips):
    return EditPlan(
        music_path="music.wav", music_start=0, music_end=20,
        clips=[TimelineClip(asset_path="v.mp4", source_start=s, source_end=s + (b - a), timeline_start=a, timeline_end=b)
               for a, b, s in clips],
    )


def test_a_clean_synced_line_passes_and_an_unmeasured_level_does_not_apply():
    # The cut at 10.65 falls between "hello" and "there"; the second clip is the line's own footage.
    result = check_line(plan((0, 10.65, 500), (10.65, 14, 110.65)), dict(VOICE, source_end=112.7),
                        TRANSCRIPT, dict(voice_db=-12, music_db=-20))
    assert result["voice_over_music_db"] == 8.0
    assert result["passes"] == dict(audible=True, no_clipped_words=True, no_cut_inside_words=True, lips_in_sync=True)
    assert check_line(plan((0, 20, 500)), dict(VOICE, source_end=112.7), TRANSCRIPT)["passes"]["audible"] is None


def test_a_cut_inside_a_word_a_clipped_word_and_lips_off_by_half_a_second_fail():
    # The cut at 10.3 lands inside "hello"; the own footage runs 0.5 s late; "there" ends after the voice.
    result = check_line(plan((0, 10.3, 500), (10.3, 14, 110.8)), VOICE, TRANSCRIPT, dict(voice_db=-18, music_db=-20))
    assert result["clipped_words"] == ["there"] and result["picture_cuts_inside_words"] == 1
    assert result["sync_offset_seconds"] == 0.5
    assert result["passes"] == dict(audible=False, no_clipped_words=False, no_cut_inside_words=False, lips_in_sync=False)
