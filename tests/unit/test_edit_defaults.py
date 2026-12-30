import subprocess

import pytest

from clipflow.agent import project
from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.project_folder import settings_file
from clipflow.core.workspace import Workspace
from clipflow.live.edits import edit_format, projects
from clipflow.live.edits.versions import publish, session_files
from clipflow.live.review import feedback
from clipflow.setup import settings


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    for key in settings.CHOICES:
        monkeypatch.delenv(key, raising=False)
    yield
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "none.json"))
    settings.refresh()


def movie(path, size, fps, seconds=0.2):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=red:s={size}:r={fps}:d={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(path)], check=True)
    return path


def edit(*clips):
    rows, at = [], 0
    for name, seconds in clips:
        rows.append(dict(asset_path=name, source_start=0, source_end=seconds, timeline_start=at, timeline_end=at + seconds))
        at += seconds
    return dict(clips=rows, music_path="song.wav", music_start=0, music_end=at)


@pytest.fixture
def live(tmp_path):
    """A workspace whose player shows one 1080p version."""
    folder = tmp_path / "output/live"
    publish(movie(tmp_path / "v1.mp4", "1920x1080", 24), folder, why="A first version for the test.")
    return folder


def _first_plan():
    return {"edit": edit(("v1.mp4", 1)), "width": 1920, "height": 1080, "fps": 24}


def _start_another_edit(live):
    first = projects.sessions(live)[0]["id"]
    projects.announce(live, title="Another edit")
    return first


def test_the_footage_with_most_screen_time_sets_the_format(tmp_path):
    ws = Workspace(tmp_path)
    movie(tmp_path / "short.mp4", "1280x720", 60)
    movie(tmp_path / "main.mp4", "2560x1072", "24000/1001")
    plan = {"edit": edit(("short.mp4", 1), ("main.mp4", 4))}
    filled, notes = project.fill_project(ws, plan)
    assert (filled.width, filled.height, filled.fps) == (1920, 804, 24)
    assert "24 fps" in notes["footage_format"]["note"]
    # What the plan says wins, and one given side keeps the other from being guessed.
    typed, _ = project.fill_project(ws, ProjectPlan.model_validate(dict(plan, width=640, fps=30)))
    assert (typed.width, typed.height, typed.fps) == (640, 720, 30)
    linked, _ = project.fill_project(ws, {"edit": dict(plan["edit"], transition_fps=30)})
    assert linked.fps == 30
    missing = {"edit": edit(("gone.mp4", 1))}
    assert project.fill_project(ws, missing) == (ProjectPlan.model_validate(missing), {})


def test_saved_format_keeps_portrait_and_respects_explicit_plan(tmp_path):
    workspace = Workspace(tmp_path)
    movie(tmp_path / "portrait.mp4", "360x640", 24)
    settings.save("CLIPFLOW_RESOLUTION", "2160")
    settings.save("CLIPFLOW_FPS", "60")
    plan = {"edit": edit(("portrait.mp4", 1))}
    filled, _ = project.fill_project(workspace, plan)
    assert (filled.width, filled.height, filled.fps) == (2160, 3840, 60)
    given = dict(plan, width=720, height=1280, fps=30)
    assert project.fill_project(workspace, given)[0] == ProjectPlan.model_validate(given)


def test_the_picked_size_holds_for_old_plans_until_another_is_named(tmp_path, live):
    ws = Workspace(tmp_path)
    old = ProjectPlan.model_validate(_first_plan())
    (tmp_path / "project.json").write_text(old.model_dump_json())
    assert project.fill_project(ws, "project.json") == (old, {})

    assert edit_format.choose(live, (3840, 2160), (1920, 1080)) is False and feedback.notes(live) == []
    for plan in ("project.json", old, old.model_dump(mode="json")):
        made, notes = project.fill_project(ws, plan)
        assert (made.width, made.height, made.fps) == (3840, 2160, 24) and "3840\u00d72160" in notes["format_choice"]["note"]

    # Animations are made for exact pixels, so the agent has to render them again.
    animated = dict(old.model_dump(mode="json"), animation=[dict(id="pulse", kind="flash", start=0, end=5)])
    made, notes = project.fill_project(ws, animated)
    assert made == ProjectPlan.model_validate(animated) and "render them again" in notes["format_choice"]["note"]

    made, notes = project.fill_project(ws, "project.json", user_size=[1280, 720])
    assert made.height == 720 and project.fill_project(ws, "project.json")[0].height == 720
    with pytest.raises(ValueError, match="even numbers"):
        project.fill_project(ws, "project.json", user_size=[1281, 720])


def test_the_picked_rate_moves_old_plans_or_tells_why_not(tmp_path, live):
    ws = Workspace(tmp_path)
    movie(tmp_path / "main.mp4", "1920x1080", 24, seconds=2)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=d=2", str(tmp_path / "song.wav")], check=True)
    old = {"edit": edit(("main.mp4", 2)), "width": 1920, "height": 1080, "fps": 24, "adjustments": [dict(start=12, end=24)]}
    edit_format.choose_rate(live, 60)
    made, notes = project.fill_project(ws, old)
    assert made.fps == 60 and (made.adjustments[0].start, made.adjustments[0].end) == (30, 60)
    assert notes["format_choice"]["was_fps"] == 24 and project.output_range(notes, 12, 24) == (30, 60)
    assert project.fill_project(ws, made) == (made, {}) and project.output_range({}, 1, None) == (1, None)

    animated = dict(old, animation=[dict(id="pulse", kind="flash", start=0, end=5)])
    made, notes = project.fill_project(ws, animated)
    assert made == ProjectPlan.model_validate(animated) and "stays at 24 fps" in notes["format_choice"]["note"]
    assert "was_fps" not in notes["format_choice"]

    # What the user says in the chat works without the player too, and replaces the pick.
    assert project.fill_project(ws, old, user_fps=30)[0].fps == 30 and edit_format.chosen_rate(live) == 30
    first = _start_another_edit(live)
    assert edit_format.chosen_rate(live) is None and edit_format.chosen_rate(live, first) == 30


def test_another_shape_becomes_a_note_and_stays_with_its_edit(tmp_path, live):
    ws = Workspace(tmp_path)
    plan = _first_plan()
    assert edit_format.choose(live, (1080, 1920), (1920, 1080)) is True
    made, notes = project.fill_project(ws, plan)
    assert made == ProjectPlan.model_validate(plan) and "Reframe every shot" in notes["format_choice"]["note"]
    assert "1080\u00d71920" in feedback.notes(live, include_resolved=False)[0]["text"]
    assert project.fill_project(ws, dict(plan, width=1080, height=1920))[1] == {}

    edit_format.choose(live, (1080, 1080), (1920, 1080))  # Only the last pick waits for the agent.
    assert [note["status"] for note in feedback.notes(live)] == ["resolved", "pending"]

    first = _start_another_edit(live)
    assert edit_format.chosen(live) is None and edit_format.chosen(live, first) == (1080, 1080)
    publish(movie(tmp_path / "v2.mp4", "640x360", 24), live, why="A version of another edit.")
    projects.restore(live, first)
    assert edit_format.chosen(live) == (1080, 1080) and len(session_files(live)) == 1


def test_a_size_picked_before_the_first_version_goes_to_the_edit_that_starts(tmp_path):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    edit_format.record(folder, (1080, 1920))
    projects.announce(folder, title="First edit")
    assert edit_format.chosen(folder) == (1080, 1920)
    edit_format.clear(folder)
    assert edit_format.chosen(folder) is None and projects.title(folder) == "First edit"


def test_offered_sizes_keep_the_shape(subtests):
    for size, large in (
        ((1920, 1080), (3840, 2160)), ((1920, 804), (3840, 1608)),
        ((1080, 1920), (2160, 3840)), ((1080, 1080), (2160, 2160)),
    ):
        with subtests.test(size=size):
            same, others = edit_format.offers(size)
            assert same[1][0] == size and same[3] == (large, "4K")
            assert all(edit_format.same_shape(size, other) for other, _ in same)
            assert not any(edit_format.same_shape(size, other) for other, _ in others)


def test_settings_fill_quality():
    assert project.summary() == {}
    settings.save("CLIPFLOW_VIDEO_CRF", "0")
    assert project.summary() == dict(crf=0)


def test_settings_fill_quality_of_an_inline_plan_only(tmp_path):
    settings.save("CLIPFLOW_VIDEO_CRF", "14")
    ws, plan = Workspace(tmp_path), {"edit": edit(("gone.mp4", 1))}
    filled, notes = project.fill_project(ws, plan)
    assert filled.crf == 14 and notes["user_defaults"]["crf"] == 14
    assert project.fill_project(ws, dict(plan, crf=20))[0].crf == 20


def test_a_wrong_value_is_refused_and_a_typo_in_the_file_keeps_the_default():
    for value, reason in (("52", "from 0 to 51"), ("1.5", "whole number")):
        with pytest.raises(ValueError, match=reason):
            settings.save("CLIPFLOW_VIDEO_CRF", value)
    settings_file().write_text('{"CLIPFLOW_VIDEO_CRF": "big", "CLIPFLOW_VIDEO_SIZE": "1920x1080"}', encoding="utf-8")
    assert project.summary() == {}
    row = next(r for r in settings.describe() if r["key"] == "CLIPFLOW_VIDEO_CRF")
    assert row["chosen"] == ""
