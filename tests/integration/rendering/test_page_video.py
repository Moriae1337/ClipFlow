"""Check page rendering: refusals offline, and one real transparent video where Chrome is installed."""

import json

import pytest

from clipflow import sdk
from clipflow.core import processes
from clipflow.core.paths import hyperframes_paths

SIZE = dict(width=64, height=36, duration_frames=6)
PAGE = """<canvas width="64" height="36"></canvas><script>
const c = document.querySelector("canvas").getContext("2d");
window.draw = frame => { c.clearRect(0, 0, 64, 36); c.fillStyle = "rgba(255, 0, 0, .5)"; c.fillRect(0, 0, 8 * (frame + 1), 36); };
</script>"""


def test_refuse_before_starting_chrome(tmp_path, monkeypatch):
    monkeypatch.setattr("clipflow.picture.graphics.page_video.hyperframes_paths", lambda: pytest.fail("started"))
    (tmp_path / "art.html").write_text(PAGE)
    (tmp_path / "old.mov").write_bytes(b"keep")
    for output, options, error in (
        ("old.mov", {}, FileExistsError), ("new.gif", {}, ValueError), ("look", dict(stills=[6]), ValueError),
        ("new.mov", dict(fps=0), ValueError), ("../new.mov", {}, ValueError),
    ):
        with pytest.raises(error):
            sdk.render_page(tmp_path, "art.html", output, **SIZE, **options)
    assert (tmp_path / "old.mov").read_bytes() == b"keep"


def test_render_transparent_frames_and_report_errors(tmp_path):
    from clipflow.setup import settings

    settings.apply()
    try:
        node, cli = hyperframes_paths()
    except (OSError, ValueError):
        pytest.skip("HyperFrames is not installed")
    found = processes.run([str(node), str(cli), "browser", "path"], capture_output=True, text=True)
    if found.returncode:
        pytest.skip("Chrome for rendering is not installed")
    (tmp_path / "art.html").write_text(PAGE)
    assert sdk.render_page(tmp_path, "art.html", "art.mov", **SIZE)["files"] == ["art.mov"]
    probe = processes.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(tmp_path / "art.mov")])
    stream = json.loads(probe)["streams"][0]
    assert (stream["nb_frames"], stream["r_frame_rate"], stream["pix_fmt"]) == ("6", "24/1", "rgba")
    raw = processes.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "art.mov"), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    third = raw[2 * 64 * 36 * 4:]
    assert third[20 * 4 + 3] in (127, 128) and third[30 * 4 + 3] == 0

    sdk.render_page(tmp_path, "art.html", "look", **SIZE, stills=[0, 5])
    assert sorted(path.name for path in (tmp_path / "look").iterdir()) == ["frame_000000.png", "frame_000005.png"]
    (tmp_path / "bad.html").write_text('<canvas width="64" height="36"></canvas><script src="gone.js"></script>')
    with pytest.raises(RuntimeError, match="Missing file: gone.js"):
        sdk.render_page(tmp_path, "bad.html", "bad.mov", **SIZE)
    assert not (tmp_path / "bad.mov").exists() and not list(tmp_path.glob(".*.mov"))
