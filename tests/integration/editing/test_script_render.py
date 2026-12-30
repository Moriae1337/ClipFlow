"""Render the frame function of a saved script in several processes and redraw only a changed range."""

import json
import subprocess
import sys

import av
import numpy as np
import pytest

from clipflow.editing.project.script_render import render_script, split_parts
from clipflow.live.edits.versions import publish
from clipflow.live.review import feedback, journal

SCRIPT = '''
import sys, json, os
from functools import lru_cache
from pathlib import Path
import numpy as np
from clipflow.sdk import EditSources

shift = json.loads(Path("shift.json").read_text())
sources = EditSources(".", __file__, fps=30)

@lru_cache(1)
def picture():
    return np.full((36, 64, 3), 40, "uint8")

def draw(n):
    with open(f"drawn-{os.getpid()}.txt", "a") as log:
        log.write(f"{n}\\n")
    image = picture().copy()
    image[:, :, 1] = n + (shift["add"] if shift["from"] <= n < shift["to"] else 0)
    if n == 100:
        sources.track("flash", 100, 4)
    return image

if __name__ == "__main__":
    print(json.dumps(sources.render(draw, 144, "film.mp4", cuts=[60], together=[(55, 65)], **json.loads(sys.argv[1]))))
    print(json.dumps([cue.name for cue in sources.cues.values()]))
'''


def _greens(path):
    with av.open(str(path)) as movie:
        frames = [(frame.pts * frame.time_base, frame.to_ndarray(format="rgb24")[18, 32, 1]) for frame in movie.decode(video=0)]
    assert [round(at * 30) for at, _ in frames] == list(range(len(frames)))
    return np.array([green for _, green in frames], int)


def _render(folder, add=0, start=0, end=0, **options):
    (folder / "shift.json").write_text(json.dumps({"add": add, "from": start, "to": end}))
    for log in folder.glob("drawn-*.txt"):
        log.unlink()
    result = subprocess.run([sys.executable, "edit.py", json.dumps(options)], cwd=folder, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    drawn = [[int(n) for n in log.read_text().split()] for log in folder.glob("drawn-*.txt")]
    report, cues = map(json.loads, result.stdout.splitlines())
    return report, cues, drawn


def test_a_new_version_redraws_only_the_changed_range(tmp_path):
    live = tmp_path / "output/live"
    live.mkdir(parents=True)
    (tmp_path / "edit.py").write_text(SCRIPT, encoding="utf-8")
    report, cues, drawn = _render(tmp_path, workers=2)
    event, = journal.entries(live)
    assert (event["source"], event["phase"], event["count"], event["note"]) == ("SDK", "done", 1, "")
    assert "film.mp4" in event["text"]
    assert (report["frames"], report["redrawn"], report["workers"], cues) == (144, 144, 2, ["flash"])
    assert sorted(n for log in drawn for n in log) == list(range(144)) and len(drawn) == 2
    # One process draws a range whose frames need earlier ones, in order.
    assert any([n for n in log if 55 <= n < 65] == list(range(55, 65)) for log in drawn)
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144)).max() <= 3
    snapshot = publish(tmp_path / "film.mp4", tmp_path / "live", why="Check the ordered shot.")
    assert not feedback.read_navigation(snapshot)
    assert not list(snapshot.parent.glob(".anchors-*.json"))

    report, cues, _ = _render(tmp_path, add=60, start=110, end=115, workers=2, changed=[[110, 115]])
    assert report["redrawn"] < 60 and cues == ["flash"]
    expected = np.arange(144)
    expected[110:115] += 60
    assert np.abs(_greens(tmp_path / "film.mp4") - expected).max() <= 3

    # A wrong claim is caught by the sample frame of every kept part.
    report, _, drawn = _render(tmp_path, add=30, start=0, end=144, workers=2, changed=[[0, 1]])
    assert report["redrawn"] == 144
    assert [n for log in drawn for n in log if 55 <= n < 65] == list(range(55, 65))
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144) - 30).max() <= 3


def test_split_parts_starts_at_cuts_and_keeps_ordered_ranges_whole():
    parts = split_parts(200, cuts=[70], together=[(64, 76)])
    assert [n for a, b in parts for n in range(a, b)] == list(range(200))
    assert (64, 76) in parts and max(b - a for a, b in parts) <= 48
    assert (70, 100) not in parts and split_parts(1) == [(0, 1)]
    with pytest.raises(ValueError, match="inside the film"):
        split_parts(10, together=[(5, 11)])


def test_script_activity_stays_in_live_and_does_not_change_the_result(tmp_path):
    from clipflow.sdk import EditSources, audition

    live = tmp_path / "output/live"
    live.mkdir(parents=True)
    (tmp_path / "edit.py").write_text("private_value = 24")
    sources = EditSources(tmp_path, "edit.py", fps=24)
    seen = []

    def draw(frame):
        if frame == 48:
            seen.extend(journal.entries(live))
        return np.zeros((16, 16, 3), "uint8")

    report = sources.render(draw, 96, "film.mp4", workers=1)
    assert report["frames"] == 96 and "progress" not in report
    assert len(seen) == 1 and seen[0]["phase"] == "working" and "50%" in seen[0]["note"]
    assert sources.finish("film.mp4")["video"] == "film.mp4"
    with pytest.raises(ValueError, match="nonnegative"):
        audition(workspace=tmp_path, video="media/private/clip.mp4", start_frame=-1,
                 duration_frames=4, candidates=[], intent="private instructions")
    rows = journal.entries(live)
    assert [(row["phase"], row["note"]) for row in rows] == [("done", ""), ("done", ""), ("failed", "ValueError")]
    assert "clip.mp4" in rows[-1]["text"] and b"private" not in (live / journal.DB).read_bytes().lower()
    assert journal.files(live) == []


def test_unavailable_activity_log_preserves_script_errors(tmp_path):
    from clipflow.sdk import audition

    live = tmp_path / "output/live"
    live.mkdir(parents=True)
    (live / journal.DB).mkdir()
    with pytest.raises(ValueError, match="nonnegative"):
        audition(tmp_path, "clip.mp4", -1, 4, [])


def test_a_failed_drawing_keeps_the_earlier_video(tmp_path):
    video = tmp_path / "film.mp4"
    video.write_bytes(b"earlier")

    def broken(n):
        if n == 3:
            raise OSError("picture is missing")
        return np.zeros((16, 16, 3), "uint8")

    # A function defined inside another cannot be sent to a process, so it is drawn here.
    with pytest.raises(OSError, match="picture is missing"):
        render_script(broken, 8, video, fps=24, workers=4)
    assert video.read_bytes() == b"earlier" and [p.name for p in tmp_path.iterdir()] == ["film.mp4"]
    with pytest.raises(ValueError, match="BGR uint8"):
        render_script(lambda n: np.zeros((16, 16, 3)), 8, video, fps=24)
