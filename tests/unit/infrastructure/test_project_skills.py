import shutil

import pytest

from clipflow.core.workspace import Workspace
from clipflow.setup.project_skills import FOLDERS, INSTRUCTIONS, PERFORMANCE, SOURCE, install_skills

SKILL = ".agents/skills/clipflow-editing/SKILL.md"


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_SKILLS", raising=False)
    root = tmp_path / "app"
    for name in (SKILL, ".claude/skills/clipflow-editing/SKILL.md", ".agents/skills/private/SKILL.md"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("first", encoding="utf8")
    return root


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "video").mkdir()
    return Workspace(tmp_path / "video")


def test_new_project_gets_the_skills_once(ws, source):
    assert set(install_skills(ws, source)) == {SKILL, ".claude/skills/clipflow-editing/SKILL.md", "AGENTS.md"}
    assert install_skills(ws, source) == []


def test_update_keeps_what_the_user_changed_or_deleted(ws, source):
    install_skills(ws, source)
    (ws.root / "AGENTS.md").write_text("mine", encoding="utf8")
    (ws.root / ".claude/skills/clipflow-editing/SKILL.md").unlink()
    for file in source.rglob("*.md"):
        file.write_text("second", encoding="utf8")
    assert install_skills(ws, source) == [SKILL]
    assert (ws.root / SKILL).read_text(encoding="utf8") == "second"
    assert (ws.root / "AGENTS.md").read_text(encoding="utf8") == "mine"


def test_existing_instructions_stay(ws, source):
    (ws.root / "AGENTS.md").write_text("mine", encoding="utf8")
    install_skills(ws, source)
    assert (ws.root / "AGENTS.md").read_text(encoding="utf8") == "mine"


def test_switch_and_own_checkout_write_nothing(ws, source, monkeypatch):
    assert install_skills(Workspace(source), source) == []
    monkeypatch.setenv("CLIPFLOW_SKILLS", "0")
    assert install_skills(ws, source) == []


def test_performance_links_in_new_project(ws, tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_SKILLS", raising=False)
    # Keep the installation separate from the project even with --basetemp inside the checkout.
    app = tmp_path / "app"
    for folder in FOLDERS:
        for skill in (SOURCE / folder).glob("clipflow-*"):
            shutil.copytree(skill, app / folder / skill.name)
    install_skills(ws, app)
    assert (ws.root / "AGENTS.md").read_bytes() == INSTRUCTIONS.read_bytes()
    performance = ws.root / PERFORMANCE
    for name in ("python-rendering", "effect-performance"):
        link = f"references/{name}.md"
        assert f"]({link})" in performance.read_text(encoding="utf8")
        assert (performance.parent / link).read_bytes() == (SOURCE / PERFORMANCE).parent.joinpath(link).read_bytes()
    assert not (ws.root / ".agents/skills/clipflow-picture/references/performance.md").exists()
    for folder, skill in (
        (".agents", "editing"), (".agents", "motion-design"), (".agents", "picture"),
        (".agents", "sound-design"), (".claude", "sound-design"),
    ):
        path = ws.root / folder / "skills" / f"clipflow-{skill}" / "SKILL.md"
        link = "../clipflow-performance/SKILL.md"
        assert f"]({link})" in path.read_text(encoding="utf8")
        assert (path.parent / link).is_file()
    assert PERFORMANCE in (ws.root / ".claude/skills/clipflow-performance/SKILL.md").read_text(encoding="utf8")
    assert install_skills(ws, app) == []


@pytest.mark.parametrize("state", ["original", "edited", "deleted"])
def test_performance_upgrade_preserves_local_choices(ws, source, state):
    name = ".agents/skills/clipflow-picture/references/performance.md"
    old = source / name
    old.parent.mkdir(parents=True)
    old.write_text("Previous guidance", encoding="utf8")
    install_skills(ws, source)
    old.unlink()
    current = source / PERFORMANCE
    current.parent.mkdir(parents=True)
    current.write_text("Shared guidance", encoding="utf8")
    target = ws.root / name
    if state == "edited":
        target.write_text("Local guidance", encoding="utf8")
    elif state == "deleted":
        target.unlink()

    install_skills(ws, source)
    assert (ws.root / PERFORMANCE).read_text(encoding="utf8") == "Shared guidance"
    if state == "original":
        link = "../../clipflow-performance/SKILL.md"
        assert f"]({link})" in target.read_text(encoding="utf8")
        assert (target.parent / link).resolve() == ws.root / PERFORMANCE
    elif state == "edited":
        assert target.read_text(encoding="utf8") == "Local guidance"
    else:
        assert not target.exists()
    assert install_skills(ws, source) == []


def test_every_named_skill_is_shipped():
    text = INSTRUCTIONS.read_text(encoding="utf8")
    names = {path.parent.name for path in (SOURCE / ".agents/skills").glob("clipflow-*/SKILL.md")}
    assert names and all(f"`{name}`" in text for name in names)
