import json
from fractions import Fraction

import pytest

import clipflow as cf
from clipflow.core import processes
from clipflow.picture.graphics.tools import hyperframes_paths

GRID = dict(source_id="pulse", width=320, height=180, fps=24, duration_frames=6)


@pytest.mark.parametrize("engine", ["blender", "hyperframes"])
def test_create_then_prepare_existing_script(tmp_path, engine):
    library = tmp_path / "local.js"
    library.write_text("throw Error('do not execute')")
    opts = dict(GRID, engine=engine, fps=Fraction(24000, 1001))
    extra = {"gsap": library} if engine == "hyperframes" else {}
    created = cf.create_graphics_scene(tmp_path, "art", **opts, **extra)
    assert (created["fps_num"], created["fps_den"]) == (24000, 1001)
    entry = tmp_path / "art" / ("index.html" if extra else "scene.py")
    if not extra:
        compile(entry.read_text(), str(entry), "exec")
    else:
        assert (entry.parent / "gsap.min.js").read_bytes() == library.read_bytes()
    entry.write_text("custom artwork")
    with pytest.raises(FileExistsError):
        cf.create_graphics_scene(tmp_path, "art", **opts, **extra)
    prepared = cf.prepare_graphics_scene(
        tmp_path, "art", **opts, parameters=created["parameters"], assets=created["assets"],
    )
    assert json.loads(json.dumps(prepared)) == created
    assert entry.read_text() == "custom artwork"


SIZE = dict(width=64, height=36, duration_frames=6)
PAGE = """<canvas width="64" height="36"></canvas><script>
const c = document.querySelector("canvas").getContext("2d");
window.draw = frame => { c.clearRect(0, 0, 64, 36); c.fillStyle = "rgba(255, 0, 0, .5)"; c.fillRect(0, 0, 8 * (frame + 1), 36); };
</script>"""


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
    assert cf.render_page(tmp_path, "art.html", "art.mov", **SIZE)["files"] == ["art.mov"]
    probe = processes.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(tmp_path / "art.mov")])
    stream = json.loads(probe)["streams"][0]
    assert (stream["nb_frames"], stream["r_frame_rate"], stream["pix_fmt"]) == ("6", "24/1", "rgba")
    raw = processes.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "art.mov"), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
    third = raw[2 * 64 * 36 * 4:]
    assert third[20 * 4 + 3] in (127, 128) and third[30 * 4 + 3] == 0

    cf.render_page(tmp_path, "art.html", "look", **SIZE, stills=[0, 5])
    assert sorted(path.name for path in (tmp_path / "look").iterdir()) == ["frame_000000.png", "frame_000005.png"]
    (tmp_path / "bad.html").write_text('<canvas width="64" height="36"></canvas><script src="gone.js"></script>')
    with pytest.raises(RuntimeError, match="Missing file: gone.js"):
        cf.render_page(tmp_path, "bad.html", "bad.mov", **SIZE)
    assert not (tmp_path / "bad.mov").exists() and not list(tmp_path.glob(".*.mov"))
