import subprocess

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.editing.dialogue import dialogue_timing, line_placement, source_audio

pytestmark = pytest.mark.core


def word(text, start, end):
    return dict(word=text, start=start, end=end, probability=0.9)


def transcript(segments):
    return SpeechAnalysis.model_validate(dict(file_path="s.mp4", duration=100, segments=segments))


def clip(start, end):
    return dict(source_start=start, source_end=end)


def test_a_talking_clip_with_no_voice_is_a_problem():
    clips = [clip(10, 12), clip(2, 4), clip(5, 6)]
    problems, offers = line_placement.cut_findings(clips, [(2.0, 4.0)])
    assert problems == ["clip 1 talks in the source (100%) and is silent here: pick another shot; "
                        "verify visible speech in motion"] and offers == []


def test_source_speech_uses_word_times_not_stretched_segments():
    # 48de: one line's segment spanned 34 s of fight with words only at its ends.
    analysis = transcript([
        dict(text="a b", start=10.0, end=44.0, words=[word("a", 10.0, 10.5), word("b", 43.5, 44.0)]),
        dict(text="c", start=50.0, end=51.0, words=[word("c", 50.0, 51.0)])
    ])
    speech = dialogue_timing.spoken_spans(analysis)
    assert line_placement.cut_problems([clip(20, 30)], speech) == []
    assert line_placement.cut_findings([clip(50, 51.2)], speech)[0][0].startswith("clip 0 talks in the source (83%)")


def timed(t0, t1, s0, s1):
    return dict(timeline_start=t0, timeline_end=t1, source_start=s0, source_end=s1)


def voice(line, at, s0, s1):
    return dict(line=line, at=at, duration=s1 - s0, source_start=s0, source_end=s1)


def test_own_dialogue_requires_normal_speed():
    clip = dict(timed(0, 4, 10, 12), speed=0.5)
    line = voice(0, 0, 10, 11)

    problems = line_placement.cut_problems(
        [clip], [(10, 11)], [line]
    )

    assert any("use 1.0x to preserve lip sync" in p
               for p in problems)


def test_slow_motion_allows_voiceover():
    clip = dict(timed(0, 4, 10, 12), speed=0.5)
    line = voice(0, 0, 50, 52)

    assert line_placement.cut_problems(
        [clip], [], [line]
    ) == []


def test_voice_problems_name_overrun_overlap_and_other_mouths():
    clips = [timed(0, 2, 10, 12), timed(2, 4, 50, 52)]
    speech = [(50.0, 52.0)]
    problems = line_placement.cut_problems(clips, speech, [voice(0, 0.0, 30, 32.5), voice(1, 2.0, 40, 43)])
    assert problems[0].startswith("line 1 ends 1.0 s after the edit")
    assert problems[1].startswith("line 1 starts 0.5 s before line 0 ends")
    assert problems[2].startswith("clip 1 shows another mouth talking (100%) under line 0")


def test_a_clip_synced_to_its_line_is_quiet_but_off_sync_is_named():
    speech = [(50.0, 52.0)]
    synced = line_placement.cut_problems([timed(2, 4, 50, 52)], speech, [voice(0, 2.0, 50, 52)])
    assert synced == []
    off = line_placement.cut_problems([timed(2, 4, 50, 52)], speech, [voice(0, 3.0, 50, 51)])
    assert off[0].startswith("clip 0 is line 0's own shot but its mouth is off the voice")


def test_place_lines_starts_on_the_clip_and_syncs_its_own_shot():
    clips = [timed(0, 2, 10, 12), timed(2, 4, 50, 52)]
    line = dict(line=0, at_clip=1, text="hi", source_start=51.0, source_end=52.0, duration=1.0)
    placed, voices, problems = line_placement.place_lines(clips, [line], [(9, 13), (49, 60)])
    assert placed[1]["source_start"] == 51.0 and voices[0]["at"] == 2 and problems == []
    late = dict(line, source_start=58.5, source_end=59.5)
    placed, voices, problems = line_placement.place_lines(clips, [late], [(9, 13), (49, 59.6)])
    assert problems == [] and line_placement.in_sync(placed[1], voices[0])
    assert placed[1]["source_start"] < 58.5 and voices[0]["at"] == pytest.approx(2 + 58.5 - placed[1]["source_start"])
    early = dict(line, source_start=48.76, source_end=50.5)
    placed, voices, problems = line_placement.place_lines(clips, [early], [(9, 13), (49, 60)])
    assert placed[1]["source_start"] == 49 and voices[0]["at"] == pytest.approx(1.76)
    assert line_placement.in_sync(placed[1], voices[0])
    _, _, problems = line_placement.place_lines(clips, [dict(line, at_clip=5)], [None, None])
    assert problems == ["line 0: at_clip 5 is not in this cut of 2 clips"]


def test_line_spans_resolve_segments_and_reject_bad_lines():
    analysis = transcript([
        dict(text="a", start=10.0, end=11.0, words=[word("a", 10.0, 11.0)]),
        dict(text="b", start=12.0, end=13.0, words=[word("b", 12.0, 13.0)])
    ])
    spans = line_placement.line_spans(analysis, [dict(segments=[0, 1], at_clip=2)])
    assert spans[0]["text"] == "a b" and spans[0]["at_clip"] == 2
    assert spans[0]["source_start"] <= 10.0 and spans[0]["source_end"] >= 13.0
    with pytest.raises(ValueError, match="not in the transcript"):
        line_placement.line_spans(analysis, [dict(segments=[1, 5], at_clip=0)])
    with pytest.raises(ValueError, match="whole numbers"):
        line_placement.line_spans(analysis, [dict(segments="0", at_clip=0)])


def test_a_silent_talking_clip_is_offered_its_line_its_quiet_part_or_another_shot():
    clips = [timed(0, 4, 10, 14)]
    problems, _ = line_placement.cut_findings(clips, [(10.0, 12.0)], spoken=[(7, 9.5, 10.5), (8, 10.6, 11.8), (9, 20, 21)])
    assert problems == ['clip 0 talks in the source (50%) and is silent here: give it its line ({"segments": [7, 8], '
                        '"at_clip": 0}), trim it to its quiet part (12.00-14.00 s), or pick another shot; '
                        "verify visible speech in motion"]
    # A breath or a short word is not a sentence: no problem.
    assert line_placement.cut_findings([timed(0, 1, 10, 11)], [(10.0, 10.45)])[0] == []
    assert line_placement.cut_findings([timed(0, 4, 10, 14)], [(10.0, 11.0)])[0] == []  # 25% of the clip
    assert line_placement.quiet_part(10, 14, [(10.5, 11.0), (13.8, 14.0)]) == (11.0, 13.8)
    assert line_placement.quiet_part(10, 11, [(10.2, 10.9)]) is None


def test_a_voice_starting_early_over_a_talking_clip_is_a_problem_and_named():
    clips = [dict(source_start=134.7, source_end=139.45, timeline_start=2.35, timeline_end=7.09),
             dict(source_start=75.25, source_end=78.59, timeline_start=7.09, timeline_end=10.43)]
    voice = dict(line=1, at_clip=1, at=6.46, duration=1.48, source_start=74.62, source_end=76.1)
    speech = [(138.0, 139.4)]  # the night shot talks only at its end, under the early voice
    problems, _ = line_placement.cut_findings(clips, speech, [voice])
    assert problems == ["clip 0 shows another mouth talking (94%) while line 1 plays over it (6.5-7.1 s); pick a "
                        "quiet shot or move the line"]


def test_voice_overlap_uses_source_speed_and_reports_timeline_seconds():
    rate = 0.5
    clip = dict(timed(42, 46, 10, 10 + 4 * rate), speed=rate)
    over = dict(at=43, duration=0.5, line=1, source_start=80, source_end=80.5, at_clip=1)
    issues, _ = line_placement.cut_findings([clip], [(10 + rate, 10 + 1.5 * rate)], [over])
    assert len(issues) == 1 and "while line 1 plays over it (43.0-43.5 s)" in issues[0]
    assert line_placement.cut_problems([clip], [(11, 11 + 0.5 * rate)], [over]) == []


def test_a_line_rings_on_after_its_last_word_but_stops_before_the_next():
    analysis = transcript([
        dict(text="Bye-bye now.", start=74.7, end=75.9, words=[
            word("Bye-bye", 74.7, 75.3), word("now.", 75.58, 75.92),
        ]),
        dict(text="So.", start=76.2, end=76.5, words=[word("So.", 76.2, 76.5)]),
        dict(text="Later.", start=90.0, end=91.0, words=[word("Later.", 90.0, 91.0)]),
    ])
    near, far = line_placement.line_spans(analysis, [dict(segments=[0, 0], at_clip=0), dict(segments=[2, 2], at_clip=1)])
    assert round(near["source_end"], 2) == 76.15  # 0.05 s before "So."
    assert round(far["source_end"], 2) == 91.5  # 0.5 s of tail


def test_muted_spans_find_digital_silence_but_not_short_pauses(tmp_path):
    clip = tmp_path / "half_muted.wav"
    # 2 s of tone, a 1 s pause, 1 s of tone, then 3 s of nothing.
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=7",
                    "-af", "volume=enable='between(t,2,3)+gte(t,4)':volume=0", str(clip)], check=True)
    [(a, b)] = source_audio.muted_spans(clip)
    assert abs(a - 4.0) <= 0.15 and abs(b - 7.0) <= 0.15
    assert source_audio.muted_spans(tmp_path / "missing.mp4") == []


def test_video_without_audio_has_a_finite_silent_interval(tmp_path):
    video = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1", "-an", str(video)],
                   check=True)
    assert source_audio.muted_spans(video) == [(0.0, 1.0)]
