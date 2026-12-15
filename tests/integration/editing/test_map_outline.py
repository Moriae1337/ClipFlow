"""Map outlines: a song becomes 15-30 s chapters over disjoint existing map blocks."""

import json
from types import SimpleNamespace

import pytest
from tests.integration.editing.test_block_map import indexed  # noqa: F401

from clipflow.application.editing import map_outline as module
from clipflow.application.editing.map_outline import (
    chapter_count,
    energy_profile,
    prepare_map_outline_request,
    usable_footage_per_block,
    validate_map_outline,
)
from clipflow.music.models import ActivitySample, MusicActivity

MAP = dict(format=1, source_id="src", analysis_id="a", block_seconds=30.0, blocks=[
    dict(index=i, start=i * 30.0, end=i * 30.0 + 30, summary=f"block {i}", visible_events=[f"event {i}"])
    for i in range(4)])
USABLE = {0: dict(shots=20, seconds=30.0), 1: dict(shots=30, seconds=30.0), 2: dict(shots=40, seconds=40.0),
          3: dict(shots=70, seconds=60.0)}


def chapter(end, indexes, title="beat"):
    return dict(title=title, purpose=f"{title} purpose", music_end=end, block_indexes=list(indexes))


def answer(*chapters, status="ready", unmet=()):
    return json.dumps(dict(status=status, summary="story", chapters=list(chapters), unmet_brief_parts=list(unmet)))


def activity(reason="", gaps=()):
    samples = tuple(ActivitySample(start=t, end=t + 1, energy_db=-40 + t, bass_db=0, onset_strength=0, onset_count=0)
                    for t in range(12))
    return MusicActivity(samples=samples, reliable=not reason, reason=reason, unreliable_ranges=tuple(gaps))


@pytest.mark.parametrize("song, count", [(25, 1), (30, 1), (45, 2), (127.6, 5), (300, 10)])
def test_chapter_count_spreads_the_song_over_15_to_30_second_chapters(song, count):
    assert chapter_count(song) == count
    assert count == 1 or 15 <= song / count <= 30


def test_energy_levels_span_0_to_9_and_mark_beatless_windows():
    profile = energy_profile(activity("beat_gap", gaps=[(10.0, 12.0)]), 12.0)
    assert [(w["start"], w["end"]) for w in profile] == [(0, 5), (5, 10), (10, 12)]
    assert profile[0]["level"] == 0 and profile[-1]["level"] == 9
    assert [w["beats"] for w in profile] == [True, True, False]
    assert energy_profile(activity("silent"), 12.0) == []


@pytest.mark.parametrize("frames,levels", [([], [0, 0]), ([3], [0, 9])])
def test_energy_without_a_pulse_retains_levels_but_marks_no_coverage(frames, levels):
    from clipflow.music.analysis import prepare_music_activity

    values = [1.0] * 5 + [2.0] * 5
    evidence = prepare_music_activity(values, values, values, [], frames, sr=512, duration=10)
    assert not evidence.unreliable_ranges
    profile = energy_profile(evidence, 10)
    # Without a beat boundary the activity sample spans the entire recording.
    assert [row["level"] for row in profile] == levels
    assert [row["beats"] for row in profile] == [False, False]


def test_request_is_text_only_with_usable_shots_and_song_shape():
    music = dict(song_seconds=45.0, bpm=128.04, chapter_count=2, energy=[dict(start=0, end=5, level=3, beats=True)])
    request = prepare_map_outline_request(MAP, USABLE, " Night city ", music)
    board = request.storyboard
    assert request.scene_cards == [] and board["brief"] == "Night city" and board["chapter_count"] == 2
    assert board["chapter_seconds"] == dict(min=15.0, max=30.0) and board["bpm"] == 128.0
    assert [b["usable_shots"] for b in board["blocks"]] == [20, 30, 40, 70]
    assert [b["usable_seconds"] for b in board["blocks"]] == [30.0, 30.0, 40.0, 60.0]
    assert "at least as many usable_seconds as it lasts" in request.system_prompt
    one = prepare_map_outline_request(MAP, USABLE, "x", dict(music, song_seconds=25.0, chapter_count=1))
    assert one.storyboard["chapter_seconds"] == dict(min=25.0, max=25.0)


def test_valid_outline_snaps_inner_boundaries_to_near_beats_only():
    _, chapters = validate_map_outline(answer(chapter(22.3, [1, 0]), chapter(45.4, [2])), MAP, USABLE, 45.0, 2,
                                       beats=[10.0, 22.0, 30.0])
    assert [(c["music_start"], c["music_end"]) for c in chapters] == [(0.0, 22.0), (22.0, 45.0)]
    assert chapters[0]["block_indexes"] == [0, 1] and chapters[1]["duration"] == 23.0
    _, far = validate_map_outline(answer(chapter(22.3, [0]), chapter(45, [2])), MAP, USABLE, 45.0, 2, beats=[10.0])
    assert far[0]["music_end"] == 22.3


def test_chapters_meet_exactly_after_rounding():
    # Live 9e3bbd47: separately rounded starts and durations left 57.965 s then 57.964 s.
    _, chapters = validate_map_outline(answer(chapter(22.0006, [0]), chapter(44.0004, [1]), chapter(66, [2])),
                                       MAP, USABLE, 66.0, 3, beats=[22.0006, 44.0004])
    assert [c["music_start"] for c in chapters] == [0.0, 22.001, 44.0]
    for a, b in zip(chapters, chapters[1:]):
        assert a["music_end"] == b["music_start"]
        assert abs(a["music_start"] + a["duration"] - b["music_start"]) < 1e-9
    # Chapter edits end at music_start + duration; the join must accept them as they are.
    from clipflow.application.editing.join import join_edit_plans
    from clipflow.contracts.plan import EditPlan, TimelineClip
    plans = [EditPlan(music_path="song.mp3", music_start=c["music_start"], music_end=c["music_start"] + c["duration"],
                      clips=[TimelineClip(asset_path="v.mp4", source_start=0, source_end=c["duration"],
                                          timeline_start=c["music_start"],
                                          timeline_end=c["music_start"] + c["duration"])])
             for c in chapters]
    assert join_edit_plans(plans).music_end == pytest.approx(66.0)


def test_the_last_chapter_ends_inside_the_song():
    # Live b1b51267: a 206.3325 s song rounded to a 206.333 s chapter end, past the song.
    _, chapters = validate_map_outline(answer(chapter(22, [0]), chapter(45.0005, [2])),
                                       MAP, USABLE, 45.0005, 2, beats=[])
    assert chapters[-1]["music_end"] == 45.0
    assert chapters[-1]["music_start"] + chapters[-1]["duration"] <= 45.0005


@pytest.mark.parametrize("raw, message", [
    (answer(chapter(22, [9]), chapter(45, [2])), "unknown"),
    (answer(chapter(22, [0, 0]), chapter(45, [2])), "repeat"),
    (answer(chapter(22, [0]), chapter(45, [0])), "one chapter"),
    (answer(chapter(22, [3, 2]), chapter(45, [0])), "usable shots"),
    (answer(chapter(30, [0]), chapter(22, [2]), chapter(45, [1])), "exactly 2"),
    (answer(chapter(25, [0]), chapter(20, [2])), "increase"),
    (answer(chapter(22, [0]), chapter(40, [2])), "must end"),
    (answer(chapter(12, [0]), chapter(45, [2])), "15-30"),
    (answer(chapter(22, [0]), status="insufficient_context"), "insufficient_context"),
    ("not json", "Invalid"),
])
def test_invalid_outlines_are_rejected(raw, message):
    with pytest.raises(ValueError, match=message):
        validate_map_outline(raw, MAP, USABLE, 45.0, 2, beats=[])


def test_a_chapter_needs_as_many_usable_seconds_as_it_lasts():
    thin = {**USABLE, 0: dict(shots=20, seconds=20.1)}
    with pytest.raises(ValueError, match="20.1 s of usable footage for 22.0 s; shorten"):
        validate_map_outline(answer(chapter(22, [0]), chapter(45, [2])), MAP, thin, 45.0, 2, beats=[])


def test_insufficient_context_returns_no_chapters():
    outline, chapters = validate_map_outline(answer(status="insufficient_context", unmet=["beach"]), MAP, USABLE,
                                             45.0, 2, beats=[])
    assert chapters == [] and outline.unmet_brief_parts == ["beach"]


def test_usable_footage_follows_the_mapped_blocks():
    snapshot = dict(source_id="s", analysis_id="a", shots=[
        dict(shot_id=sid, candidate=dict(source_start=start, source_end=end))
        for sid, start, end in [("a", 0, 0.5), ("b", 10, 12), ("c", 61, 62), ("d", 70, 72)]])
    block_map = dict(source_id="s", analysis_id="a", block_seconds=30)
    # The 1 s shot is cuttable but too short to time on the beat, so it adds a shot and no seconds.
    assert usable_footage_per_block(snapshot, block_map, 0.8, 1.2) == {0: dict(shots=1, seconds=2.0),
                                                                        1: dict(shots=2, seconds=2.0)}
    with pytest.raises(ValueError, match="differs"):
        usable_footage_per_block(snapshot, {**block_map, "analysis_id": "x"}, 0.8, 1.2)


class Provider:
    name, model = "fake", "fake-model"

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate(self, request, repair_hint=None):
        self.calls.append((request, repair_hint))
        return self.answers.pop(0)


@pytest.fixture
def mapped(indexed, tmp_path, monkeypatch):  # noqa: F811
    from tests.integration.editing.test_block_map import ANSWER, FakeProvider

    from clipflow.application.editing.block_map import map_source_blocks

    source, database = indexed
    (tmp_path / "map").mkdir()
    map_source_blocks(source, database, provider=FakeProvider(ANSWER), output_path=tmp_path / "map" / "map.json")
    audio = tmp_path / "song.mp3"
    audio.write_bytes(b"song")
    music = SimpleNamespace(duration=45.0, bpm=120.0, beats=[SimpleNamespace(time=t) for t in (21.8, 30.0)])
    monkeypatch.setattr(module, "_analyze_music", lambda path: SimpleNamespace(music=music, activity=activity()))
    return tmp_path / "map" / "map.json", audio, database


def test_outline_writes_chapter_selections_and_reuses_the_cache(mapped, tmp_path):
    from clipflow.application.editing.block_selection import selection_shot_ids
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog

    block_map, audio, database = mapped
    provider = Provider(answer(chapter(22, [0], "intro"), chapter(45, [2, 1], "fight")))
    result = module.outline_map(block_map, audio, database, "grey", provider=provider, output_dir=tmp_path / "a")
    assert result["status"] == "ready" and result["model_dispatches"] == 1 and len(result["chapters"]) == 2
    report = json.loads((tmp_path / "a" / "map_outline.json").read_text(encoding="utf-8"))
    first, second = report["chapters"]
    assert (first["music_start"], first["music_end"], second["music_end"]) == (0.0, 21.8, 45.0)
    assert second["block_indexes"] == [1, 2] and first["enough_source"] is False
    assert first["usable_shots"] == 6 and first["usable_seconds"] == 29.8 and report["audio_sha256"]
    assert first["coverage"] == round(29.8 / 21.8, 2)
    selection = json.loads((tmp_path / "a" / first["selection"]).read_text(encoding="utf-8"))
    assert selection["status"] == "ready" and selection["brief"] == "grey\nChapter: intro purpose"
    assert [b["index"] for b in selection["selected_blocks"]] == [0] and selection["duration"] == 21.8
    with SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(report["source_id"], SOURCE_ANALYSIS_VERSION)
    shots = [set(selection_shot_ids(snapshot, path, 0.8)) for path in result["chapters"]]
    assert shots[0] and shots[1] and not shots[0] & shots[1]
    again = module.outline_map(block_map, audio, database, "grey", provider=Provider(), output_dir=tmp_path / "b")
    assert again["model_dispatches"] == 0
    with pytest.raises(ValueError, match="exists"):
        module.outline_map(block_map, audio, database, "grey", provider=Provider(), output_dir=tmp_path / "a")


def test_one_repair_then_failure_writes_nothing(mapped, tmp_path):
    block_map, audio, database = mapped
    provider = Provider(answer(chapter(22, [9]), chapter(45, [2])), answer(chapter(22, [0]), chapter(45, [1, 2])))
    result = module.outline_map(block_map, audio, database, "x", provider=provider, output_dir=tmp_path / "r")
    assert result["model_dispatches"] == 2 and "unknown block indexes" in provider.calls[1][1]
    bad = Provider(answer(chapter(22, [9]), chapter(45, [2])), answer(chapter(22, [8]), chapter(45, [2])))
    with pytest.raises(ValueError, match="unknown"):
        module.outline_map(block_map, audio, database, "y", provider=bad, output_dir=tmp_path / "f")
    assert not (tmp_path / "f").exists()


def test_thin_chapters_take_free_neighbour_blocks_only():
    from clipflow.application.editing.map_outline import widen_chapter_blocks
    footage = {i: dict(shots=10, seconds=10.0) for i in range(8)}
    footage[5] = dict(shots=95, seconds=50.0)
    chapters = [dict(index=0, duration=20.0, block_indexes=[1]),
                dict(index=1, duration=20.0, block_indexes=[3, 4])]
    widen_chapter_blocks(chapters, footage, set(range(8)) - {6})
    # Chapter 0 (0.5x) goes first and takes 0 and 2; chapter 1 cannot take owned 2, too-big 5 or unmapped 6.
    assert chapters[0]["block_indexes"] == [0, 1, 2] and chapters[0]["added_block_indexes"] == [0, 2]
    assert chapters[1]["block_indexes"] == [3, 4, 7] and chapters[1]["added_block_indexes"] == [7]


def test_a_gap_block_stays_with_the_chapter_around_it():
    from clipflow.application.editing.map_outline import widen_chapter_blocks
    footage = {i: dict(shots=5, seconds=5.0) for i in range(10)}
    # Block 3 sits inside chapter 0 (2 and 4) and three blocks from the thinner chapter 1 (6).
    chapters = [dict(index=0, duration=10.0, block_indexes=[2, 4]), dict(index=1, duration=20.0, block_indexes=[6])]
    widen_chapter_blocks(chapters, footage, set(range(10)))
    assert 3 in chapters[0]["block_indexes"] and 3 not in chapters[1]["block_indexes"]


def test_both_outlines_keep_credits_and_previews_out_unless_the_brief_asks():
    from clipflow.application.editing.map_outline import EPISODE_OUTLINE_PROMPT, MAP_OUTLINE_PROMPT

    for prompt in (MAP_OUTLINE_PROMPT, EPISODE_OUTLINE_PROMPT):
        assert "closing credits, a next-episode preview or a recap hold no story" in prompt
        assert "only when the brief asks for them" in prompt
