"""Save an edit style in one project and reuse it in another."""

from pathlib import Path

import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.effects.custom_recipes import load_custom, save_custom
from clipflow.picture.effects.python.python_library import CustomVFXLibrary
from clipflow.sdk import save_style
from tests.helpers.library import TEXT, style_projects

pytest.importorskip("mcp")

projects = pytest.fixture(style_projects)


def test_style_reaches_another_project_with_its_effects(projects):
    (root, _), (other, _) = projects
    recipe = save_custom(Workspace(root), name="Rush", fps=30, frames=6,
                  stack={"effects": [{"kind": "zoom_blur", "amount": 0.2}]})["id"]
    (root / "effect.py").write_text("def render(frame, context, params):\n    return frame\n")
    package = CustomVFXLibrary(root).save("bend", source="effect.py", preview="preview.mp4", name="Bend",
                                          description="Bend the lens")
    script = "python:" + package["revision"]
    (root / "original.mov").write_bytes((root / "preview.mp4").read_bytes() + b"original")
    (root / "style.md").write_text(TEXT + f"Effect: `{recipe}`, `{script}`\nSound: `shared:sfx/hits/deep hit 2.wav`\n")
    saved = save_style(root, name="Night drive", style="style.md", preview="preview.mp4",
                 reference="original.mov")
    assert saved["shared_effects"] == [recipe, script]

    folder = Path(saved["path"])
    assert (folder / "style.md").read_text() == (root / "style.md").read_text()
    assert (folder / "preview.mp4").read_bytes() == (root / "preview.mp4").read_bytes()
    assert (folder / "reference.mov").read_bytes() == (root / "original.mov").read_bytes()
    assert load_custom(Workspace(other), recipe, frames=6, as_stack=True)["id"] == recipe
    assert CustomVFXLibrary(other).list_packages(personal=True) == ["bend"]


def test_save_refuses_what_other_projects_cannot_find(projects, tmp_path):
    root, _ = projects[0]
    recipe = save_custom(Workspace(root), name="Rush", fps=30, frames=6, stack={"effects": [{"kind": "zoom_blur"}]})["id"]
    for lost in ("shared:sfx/hits/gone.wav", "project:0a1b2c3d/hit.wav", "custom:" + "0" * 64):
        (root / "style.md").write_text(TEXT + f"`{recipe}` with `{lost}`\n")
        with pytest.raises(ValueError, match="cannot find"):
            save_style(root, name="Night drive", style="style.md")
    assert not (tmp_path / "data/library/styles").exists()
    assert not (tmp_path / "data/library/effects/vfx/recipes").exists()  # Nothing is shared by a refused save.
    for name in ("../out", ".hidden", "nul", "a/b"):
        with pytest.raises(ValueError):
            save_style(root, name=name, style="style.md")


def test_update_keeps_the_previous_version_and_reports_lost_sounds(projects, tmp_path):
    root, _ = projects[0]
    (root / "style.md").write_text(TEXT + "`shared:sfx/hits/deep hit 2.wav`\n")
    save_style(root, name="Night drive", style="style.md", preview="preview.mp4", reference="preview.mp4")
    (root / "style.md").write_text(TEXT.replace("calm", "silent") + "`shared:sfx/hits/deep hit 2.wav`\n")
    with pytest.raises(ValueError, match="replace=true"):
        save_style(root, name="Night Drive", style="style.md")
    save_style(root, name="Night Drive", style="style.md", replace=True)
    styles = tmp_path / "data/library/styles"
    current = styles / "Night Drive"
    assert (current / "reference.mp4").is_file()
    assert not (current / "preview.mp4").exists()
    assert "silent" in (current / "style.md").read_text()
    [kept] = (styles / ".previous").iterdir()
    assert "calm" in (kept / "style.md").read_text() and (kept / "preview.mp4").is_file()
    (tmp_path / "data/sfxs/hits/deep hit 2.wav").unlink()
    with pytest.raises(ValueError, match="cannot find"):
        save_style(root, name="Night drive", style="style.md", replace=True)
    assert (current / "style.md").is_file()
