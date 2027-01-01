import subprocess

import pytest

from clipflow.agent.project import frame_format
from clipflow.core.workspace import Workspace
from clipflow.live.edits import edit_format, projects
from clipflow.live.edits.versions import publish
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


@pytest.fixture
def live(tmp_path):
    """A workspace whose player shows one 1080p version."""
    folder = tmp_path / "output/live"
    publish(movie(tmp_path / "v1.mp4", "1920x1080", 24), folder, why="A first version for the test.")
    return folder


def _start_another_edit(live):
    first = projects.sessions(live)[0]["id"]
    projects.announce(live, title="Another edit")
    return first


def test_the_footage_sets_the_format(tmp_path):
    movie(tmp_path / "main.mp4", "2560x1072", "24000/1001")
    assert frame_format(Workspace(tmp_path), "main.mp4") == dict(width=1920, height=804, fps=24)


def test_what_the_user_picked_in_live_wins_over_defaults(tmp_path, live):
    settings.save("CLIPFLOW_FPS", "30")
    assert edit_format.choose(live, (3840, 2160), (1920, 1080)) is False and feedback.notes(live) == []
    assert frame_format(Workspace(tmp_path), "v1.mp4") == dict(width=3840, height=2160, fps=30)
    edit_format.choose_rate(live, 60)
    assert frame_format(Workspace(tmp_path), "v1.mp4") == dict(width=3840, height=2160, fps=60)
    first = _start_another_edit(live)
    assert edit_format.chosen_rate(live) is None and edit_format.chosen_rate(live, first) == 60
    assert frame_format(Workspace(tmp_path), "v1.mp4") == dict(width=1920, height=1080, fps=30)


def test_a_render_uses_the_saved_quality_unless_told_otherwise(tmp_path, monkeypatch):
    import clipflow.agent.edit as editing

    used = []
    monkeypatch.setattr(editing, "render_script", lambda *args, crf, **options: used.append(crf) or {})
    (tmp_path / "cut.mp4").write_bytes(b"video")
    edit = editing.Edit(tmp_path, fps=24)
    edit.render(print, 1, "cut.mp4")
    settings.save("CLIPFLOW_VIDEO_CRF", "0")
    edit.render(print, 1, "cut.mp4")
    edit.render(print, 1, "cut.mp4", crf=20)
    assert used == [14, 0, 20]
