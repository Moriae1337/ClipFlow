"""Render the frame function of a saved script in several processes and redraw only a changed range."""

import json
import subprocess
import sys

import av
import numpy as np
import pytest

from clipflow.editing.project.script_render import render_script, split_parts
from clipflow.live import feedback
from clipflow.live.versions import publish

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
    (tmp_path / "edit.py").write_text(SCRIPT, encoding="utf-8")
    report, cues, drawn = _render(tmp_path, workers=2)
    assert (report["frames"], report["redrawn"], report["workers"], cues) == (144, 144, 2, ["flash"])
    assert sorted(n for log in drawn for n in log) == list(range(144)) and len(drawn) == 2
    # One process draws a range whose frames need earlier ones, in order.
    assert any([n for n in log if 55 <= n < 65] == list(range(55, 65)) for log in drawn)
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144)).max() <= 3
    # The shot changes inside an ordered range. No worker boundary is an edit here.
    snapshot = publish(tmp_path / "film.mp4", tmp_path / "live", why="Check the cut inside the ordered shot.")
    assert feedback.read_navigation(snapshot) == dict(cuts=[60], frames=144, fps=30, segments=[])

    report, cues, _ = _render(tmp_path, add=60, start=110, end=115, workers=2, changed=[[110, 115]])
    assert report["redrawn"] < 60 and cues == ["flash"]
    expected = np.arange(144) + np.where((np.arange(144) >= 110) & (np.arange(144) < 115), 60, 0)
    assert np.abs(_greens(tmp_path / "film.mp4") - expected).max() <= 3

    # A wrong claim is caught by the sample frame of every kept part.
    report, _, drawn = _render(tmp_path, add=30, start=0, end=144, workers=2, changed=[[0, 1]])
    assert report["redrawn"] == 144
    assert [n for log in drawn for n in log if 55 <= n < 65] == list(range(55, 65))
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144) - 30).max() <= 3
    (tmp_path / "film.mp4").write_bytes(b"replaced")
    assert not feedback.navigation(tmp_path / "film.mp4")["cuts"]


def test_split_parts_starts_at_cuts_and_keeps_ordered_ranges_whole():
    parts = split_parts(200, cuts=[70], together=[(64, 76)])
    assert [n for a, b in parts for n in range(a, b)] == list(range(200))
    assert (64, 76) in parts and max(b - a for a, b in parts) <= 48
    assert (70, 100) not in parts and split_parts(1) == [(0, 1)]
    with pytest.raises(ValueError, match="inside the film"):
        split_parts(10, together=[(5, 11)])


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
