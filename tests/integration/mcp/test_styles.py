"""Save an edit style in one project and reuse it in another."""

import asyncio
import json
import subprocess
from types import SimpleNamespace

import pytest

from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.python.python_library import CustomVFXLibrary

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

TEXT = "# Night drive\n\nA calm road turns into a rush.\n\n## Traits\n"


@pytest.fixture
def projects(tmp_path, monkeypatch):
    """Open two projects that share one library."""
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "data/library"))
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(tmp_path / "cache"))
    sound = tmp_path / "data/sfxs/hits/deep hit 2.wav"
    sound.parent.mkdir(parents=True)
    sound.write_bytes(b"sound")
    roots = [tmp_path / name for name in ("first", "second")]
    for root in roots:
        root.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=24:d=0.25",
                    "-pix_fmt", "yuv420p", str(roots[0] / "preview.mp4")], check=True)
    return [(root, create_server(SimpleNamespace(workspace=Workspace(root)))) for root in roots]


def call(server, action, **options):
    reply = asyncio.run(server.call_tool("compose_layers", dict(action=action, options=options)))
    return json.loads(reply[0].text)


def test_style_reaches_another_project_with_its_effects(projects):
    (root, first), (other, second) = projects
    assert call(second, "styles") == {"styles": []}
    recipe = call(first, "save_recipe", name="Rush", fps=30, frames=6,
                  stack={"effects": [{"kind": "zoom_blur", "amount": 0.2}]})["id"]
    (root / "effect.py").write_text("def render(frame, context, params):\n    return frame\n")
    package = CustomVFXLibrary(root).save("bend", source="effect.py", preview="preview.mp4", name="Bend",
                                          description="Bend the lens")
    script = "python:" + package["revision"]
    (root / "original.mov").write_bytes((root / "preview.mp4").read_bytes() + b"original")
    (root / "style.md").write_text(TEXT + f"Effect: `{recipe}`, `{script}`\nSound: `shared:sfx/hits/deep hit 2.wav`\n")
    saved = call(first, "save_style", name="Night drive", style="style.md", preview="preview.mp4",
                 reference="original.mov")
    assert saved["shared_effects"] == [recipe, script]

    assert call(second, "styles")["styles"] == [
        dict(name="Night drive", summary="A calm road turns into a rush.", videos=["reference", "preview"])]
    opened = call(second, "style", name="night DRIVE")
    assert recipe in opened["instruction"] and "missing" not in opened
    assert (other / opened["preview"]).read_bytes() == (root / "preview.mp4").read_bytes()
    assert opened["reference"].endswith("reference.mov")
    assert (other / opened["reference"]).read_bytes() == (root / "original.mov").read_bytes()
    assert call(second, "recipe", recipe_id=recipe, frames=6, as_stack=True)["id"] == recipe
    assert CustomVFXLibrary(other).list_packages(personal=True) == ["bend"]


def test_save_refuses_what_other_projects_cannot_find(projects, tmp_path):
    root, server = projects[0]
    recipe = call(server, "save_recipe", name="Rush", fps=30, frames=6, stack={"effects": [{"kind": "zoom_blur"}]})["id"]
    for lost in ("shared:sfx/hits/gone.wav", "project:0a1b2c3d/hit.wav", "custom:" + "0" * 64):
        (root / "style.md").write_text(TEXT + f"`{recipe}` with `{lost}`\n")
        with pytest.raises(ToolError, match="cannot find"):
            call(server, "save_style", name="Night drive", style="style.md")
    assert not (tmp_path / "data/library/styles").exists()
    assert not (tmp_path / "data/library/effects/vfx/recipes").exists()  # Nothing is shared by a refused save.
    for name in ("../out", ".hidden", "nul", "a/b"):
        with pytest.raises(ToolError):
            call(server, "save_style", name=name, style="style.md")


def test_update_keeps_the_previous_version_and_reports_lost_sounds(projects, tmp_path):
    root, server = projects[0]
    (root / "style.md").write_text(TEXT + "`shared:sfx/hits/deep hit 2.wav`\n")
    call(server, "save_style", name="Night drive", style="style.md", preview="preview.mp4", reference="preview.mp4")
    (root / "style.md").write_text(TEXT.replace("calm", "silent") + "`shared:sfx/hits/deep hit 2.wav`\n")
    with pytest.raises(ToolError, match="replace=true"):
        call(server, "save_style", name="Night Drive", style="style.md")
    call(server, "save_style", name="Night Drive", style="style.md", replace=True)
    styles = tmp_path / "data/library/styles"
    assert call(server, "styles")["styles"][0]["videos"] == ["reference"]  # An old example would show the old style.
    assert [row["summary"] for row in call(server, "styles")["styles"]] == ["A silent road turns into a rush."]
    [kept] = (styles / ".previous").iterdir()
    assert "calm" in (kept / "style.md").read_text() and (kept / "preview.mp4").is_file()
    (tmp_path / "data/sfxs/hits/deep hit 2.wav").unlink()
    assert call(server, "style", name="Night drive")["missing"] == ["shared:sfx/hits/deep hit 2.wav"]
    with pytest.raises(ToolError, match="Saved styles: Night Drive"):
        call(server, "style", name="Day drive")
