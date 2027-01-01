import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

import av
import numpy as np
import pytest

from clipflow.agent.project import deliver
from clipflow.core.workspace import Workspace
from clipflow.editing.script_render import render_script, split_parts
from clipflow.live.edits import edit_format
from clipflow.live.review import journal


def test_delivery_copies_mp4_without_overwriting_or_escaping(tmp_path):
    workspace = Workspace(tmp_path)
    av = pytest.importorskip("av")
    source = tmp_path / "output/mcp/test/composition.mp4"
    source.parent.mkdir(parents=True)
    with av.open(str(source), "w") as media:
        track = media.add_stream("libx264", rate=24)
        track.width, track.height = 64, 48
        media.mux(track.encode(av.VideoFrame(64, 48, "yuv420p")))
        media.mux(track.encode())
    options = {"video": str(source), "filename": "final.mp4"}
    result = deliver(workspace, **options)
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["output"] == "output/final/final.mp4"
    assert (tmp_path / result["output"]).read_bytes() == source.read_bytes()
    assert result["bytes"] == source.stat().st_size
    assert result["video"] == dict(codec="h264", size=[64, 48], fps=24.0, frames=1)
    placed = deliver(workspace, **dict(options, filename="V1.mp4", folder="."))
    assert placed["output"] == "V1.mp4" and (tmp_path / "V1.mp4").is_file()
    with pytest.raises(FileExistsError):
        deliver(workspace, **options)
    for name in ("../bad.mp4", "NUL.mp4", "C:bad.mp4", "bad.mp4:data"):
        with pytest.raises(ValueError):
            deliver(workspace, str(source), name)
    with pytest.raises(ValueError, match="output/final"):
        deliver(workspace, str(source), "bad.mp4", folder="../")
    with pytest.raises(ValueError):
        deliver(workspace, result["output"], "new.mp4")


SCRIPT = '''
import sys, json, os
from functools import lru_cache
from pathlib import Path
import numpy as np
import clipflow as cf

shift = json.loads(Path("shift.json").read_text())
edit = cf.Edit(fps=30)

@lru_cache(1)
def picture():
    return np.full((36, 64, 3), 40, "uint8")

def draw(n):
    with open(f"drawn-{os.getpid()}.txt", "a") as log:
        log.write(f"{n}\\n")
    image = picture().copy()
    image[:, :, 1] = n + (shift["add"] if shift["from"] <= n < shift["to"] else 0)
    return image

if __name__ == "__main__":
    print(json.dumps(edit.render(draw, frames=144, output="film.mp4", cuts=[60], together=[(55, 65)],
                                **json.loads(sys.argv[1]))))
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
    report = json.loads(result.stdout)
    assert report["video"] == "film.mp4" and "notes" not in report
    return report, drawn


def test_a_new_version_redraws_only_the_changed_range(tmp_path):
    live = tmp_path / "output/live"
    live.mkdir(parents=True)
    (tmp_path / "edit.py").write_text(SCRIPT, encoding="utf-8")
    report, drawn = _render(tmp_path, workers=2)
    event, = journal.entries(live)
    assert (event["source"], event["phase"], event["count"], event["note"]) == ("Python", "done", 1, "")
    assert "film.mp4" in event["text"]
    assert (report["frames"], report["redrawn"], report["workers"]) == (144, 144, 2)
    assert sorted(n for log in drawn for n in log) == list(range(144)) and len(drawn) == 2
    # One process draws a range whose frames need earlier ones, in order.
    assert any([n for n in log if 55 <= n < 65] == list(range(55, 65)) for log in drawn)
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144)).max() <= 3

    report, _ = _render(tmp_path, add=60, start=110, end=115, workers=2, changed=[[110, 115]])
    assert report["redrawn"] < 60
    expected = np.arange(144)
    expected[110:115] += 60
    assert np.abs(_greens(tmp_path / "film.mp4") - expected).max() <= 3

    # A wrong claim is caught by the sample frame of every kept part.
    report, drawn = _render(tmp_path, add=30, start=0, end=144, workers=2, changed=[[0, 1]])
    assert report["redrawn"] == 144
    assert [n for log in drawn for n in log if 55 <= n < 65] == list(range(55, 65))
    assert np.abs(_greens(tmp_path / "film.mp4") - np.arange(144) - 30).max() <= 3


def test_live_format_overrides_a_running_script(tmp_path: Path) -> None:
    import clipflow as cf

    edit = cf.Edit(tmp_path, fps=30)
    live = tmp_path / "output/live"
    live.mkdir(parents=True)
    output = "output/work/edit.mp4"
    drawn = []
    with wave.open(str(tmp_path / "mix.wav"), "wb") as sound:
        sound.setparams((1, 2, 48000, 0, "NONE", ""))
        sound.writeframes(bytes(2 * 48000 * 2))

    def draw(n: int) -> np.ndarray:
        drawn.append(n)
        return np.full((36, 64, 3), 200 if n >= 30 else 20, np.uint8)

    for size, rate in [(None, 30), ((96, 54), 60), ((54, 96), 60), ((54, 96), 24)]:
        if size:
            edit_format.record(live, size)
            edit_format.choose_rate(live, rate)
        drawn.clear()
        report = edit.render(draw, 60, output, audio="mix.wav", cuts=[7, 8, 30], together=[(25, 35)],
                             changed=[], workers=1)
        with av.open(str(tmp_path / output)) as movie:
            video = movie.streams.video[0]
            assert (video.width, video.height) == (size or (64, 36))
            assert video.average_rate == rate
            audio = movie.streams.audio[0]
            assert float(audio.duration * audio.time_base) == pytest.approx(2, abs=0.025)
            pixels = [frame.to_ndarray(format="bgr24")[10, 10, 0] for frame in movie.decode(video=0)]
        assert len(pixels) == report["frames"] == 2 * rate
        assert max(pixels[:rate]) < 30 and min(pixels[rate:]) > 190
        assert [n for n in drawn if 25 <= n < 35] == list(range(25, 35))


def test_split_parts_starts_at_cuts_and_keeps_ordered_ranges_whole():
    parts = split_parts(200, cuts=[70], together=[(64, 76)])
    assert [n for a, b in parts for n in range(a, b)] == list(range(200))
    assert (64, 76) in parts and max(b - a for a, b in parts) <= 48
    assert (70, 100) not in parts and split_parts(1) == [(0, 1)]
    with pytest.raises(ValueError, match="inside the film"):
        split_parts(10, together=[(5, 11)])


def test_a_stopped_encoder_says_why(tmp_path, monkeypatch):
    from clipflow.editing import script_render

    command = script_render._encoder
    monkeypatch.setattr(script_render, "_encoder", lambda *args: ["missing" if x == "libx264" else x for x in command(*args)])
    with pytest.raises(RuntimeError, match="(?s)Encoding frames 0-40 failed.*missing"):
        render_script(lambda n: np.zeros((720, 1280, 3), "uint8"), 40, tmp_path / "film.mp4", fps=24)
    assert not list(tmp_path.iterdir())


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


def test_renderer_never_clears_unrelated_files(tmp_path):
    video = tmp_path / "film.mp4"
    for name in (".film.parts-new", ".film.parts"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "notes.txt").write_text("keep")
    with pytest.raises(ValueError, match="cache"):
        render_script(lambda n: np.zeros((16, 16, 3), "uint8"), 1, video, fps=24)
    assert not video.exists()
    assert len(list(tmp_path.glob("*/notes.txt"))) == 2


def test_interrupted_render_keeps_cache(tmp_path, monkeypatch):
    from clipflow.editing import script_render

    video = tmp_path / "film.mp4"

    def draw(n):
        return np.full((16, 16, 3), 50, "uint8")

    render_script(draw, 1, video, fps=24)
    original = video.read_bytes()
    move = script_render.move_settled

    def fail_video(operation, source, target):
        if target == video:
            raise PermissionError("File is busy")
        return move(operation, source, target)

    with monkeypatch.context() as patch:
        patch.setattr(script_render, "move_settled", fail_video)
        with pytest.raises(PermissionError):
            render_script(draw, 1, video, fps=24)
    assert video.read_bytes() == original
    assert render_script(draw, 1, video, fps=24, changed=[])["redrawn"] == 0


def test_failed_cache_copy_leaves_no_partial_render(tmp_path, monkeypatch):
    from clipflow.editing import script_render

    def draw(n):
        return np.zeros((16, 16, 3), "uint8")

    video = tmp_path / "film.mp4"
    render_script(draw, 1, video, fps=24)
    before = set(tmp_path.iterdir())

    def fail_copy(source, target):
        target.write_bytes(b"partial")
        raise OSError("Disk full")

    monkeypatch.setattr(script_render, "copy2", fail_copy)
    with pytest.raises(OSError, match="Disk full"):
        render_script(draw, 1, video, fps=24, changed=[])
    assert set(tmp_path.iterdir()) == before


def test_disposable_preview_has_no_parts_and_preserves_edit_cache(tmp_path):
    import clipflow as cf

    edit = cf.Edit(tmp_path, fps=24)

    def draw(n):
        return np.zeros((16, 16, 3), "uint8")

    edit.render(draw, 1, "edit.mp4")
    edit.render(draw, 1, "preview.mp4", keep_parts=False)
    assert not (tmp_path / ".preview.parts").exists()
    with av.open(str(tmp_path / "preview.mp4")) as movie:
        assert len(list(movie.decode(video=0))) == 1
    with pytest.raises(ValueError, match="cache"):
        edit.render(draw, 1, "edit.mp4", keep_parts=False)
    assert edit.render(draw, 1, "edit.mp4", changed=[])["redrawn"] == 0


def test_reuse_observes_new_dimensions_for_identical_pixels(tmp_path):
    video = tmp_path / "edit.mp4"
    render_script(lambda n: np.zeros((16, 32, 3), "uint8"), 2, video, fps=24)
    render_script(lambda n: np.zeros((32, 16, 3), "uint8"), 2, video, fps=24, changed=[])
    with av.open(str(video)) as movie:
        assert (movie.streams.video[0].width, movie.streams.video[0].height) == (16, 32)


def test_damaged_cached_part_is_redrawn(tmp_path):
    video = tmp_path / "edit.mp4"

    def draw(n):
        return np.zeros((16, 16, 3), "uint8")

    render_script(draw, 2, video, fps=24)
    part, = (tmp_path / ".edit.parts").glob("*.mp4")
    part.write_bytes(b"broken")
    assert render_script(draw, 2, video, fps=24, changed=[])["redrawn"] == 2


def test_atomic_delivery_never_exposes_partial_video(tmp_path, monkeypatch):
    from clipflow.agent import project
    from tests.helpers.evidence import make_movie

    source = tmp_path / "output/work/input.mp4"
    source.parent.mkdir(parents=True)
    make_movie(source)
    target = tmp_path / "output/final/final.mp4"
    original = hashlib.sha256

    class Interrupt:
        def update(self, data):
            assert not target.exists()
            raise OSError("Interrupted")

    monkeypatch.setattr(project.hashlib, "sha256", Interrupt)
    with pytest.raises(OSError, match="Interrupted"):
        deliver(Workspace(tmp_path), str(source), target.name)
    monkeypatch.setattr(project.hashlib, "sha256", original)
    assert not list(target.parent.iterdir())


def test_render_live_keeps_only_published_video(tmp_path, monkeypatch):
    import clipflow as cf
    from clipflow.live.edits.versions import session_files

    monkeypatch.setenv("CLIPFLOW_OPEN_LIVE", "0")
    edit = cf.Edit(tmp_path, fps=24)

    def draw(n):
        return np.full((16, 16, 3), n, "uint8")

    a = edit.render_live(draw, 3, why="Set up the first cut.", title="Example")
    b = edit.render_live(draw, 3, why="Review the same timing.")
    paths = [tmp_path / item["video"] for item in (a, b)]
    assert list(session_files(tmp_path / "output/live").values()) == paths
    assert paths[0].samefile(paths[1])
    assert set(tmp_path.rglob("*.mp4")) == set(paths)
    assert not list(tmp_path.rglob("*.parts"))
    with av.open(str(paths[1])) as video:
        assert len(list(video.decode(video=0))) == 3
    c = edit.render_live(draw, 3, why="Start a fresh review.", title="Another edit")
    third = tmp_path / c["video"]
    folder = tmp_path / "output/live"
    assert list(session_files(folder).values()) == [third] and third.samefile(paths[0])
    earlier = json.loads((folder / ".sessions.json").read_text())[0]
    assert list(session_files(folder, str(earlier["started"])).values()) == paths
    export = deliver(edit.workspace, a["video"], "final.mp4")
    saved = tmp_path / export["output"]
    assert saved.read_bytes() == third.read_bytes() and not saved.samefile(third)
