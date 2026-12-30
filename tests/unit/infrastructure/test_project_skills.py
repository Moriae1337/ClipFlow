import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from clipflow.core.workspace import Workspace
from clipflow.setup.project_skills import FOLDERS, INSTRUCTIONS, PERFORMANCE, SOURCE, install_skills

CLAUDE_SKILL = ".claude/skills/clipflow-editing/SKILL.md"
SKILL = ".agents/skills/clipflow-editing/SKILL.md"


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_SKILLS", raising=False)
    root = tmp_path / "app"
    for name in (SKILL, CLAUDE_SKILL, ".agents/skills/private/SKILL.md"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("first", encoding="utf8")
    return root


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "video").mkdir()
    return Workspace(tmp_path / "video")


def test_new_project_gets_the_skills_once(ws, source):
    assert set(install_skills(ws, source)) == {SKILL, CLAUDE_SKILL, "AGENTS.md", "INDEX.md", "CLAUDE.md", "GEMINI.md"}
    assert (ws.root / "INDEX.md").read_bytes() == (SOURCE / "clipflow/setup/INDEX.md").read_bytes()
    for name in ("CLAUDE.md", "GEMINI.md"):
        assert (ws.root / name).read_text().strip() == "@AGENTS.md"
    assert install_skills(ws, source) == []


@pytest.mark.parametrize("skill", [SKILL, CLAUDE_SKILL])
def test_upgrade_removes_only_unchanged_retired_references(ws, source, skill):
    refs = (source / skill).parent / "references"
    refs.mkdir()
    for name in ("old.md", "edited.md"):
        (refs / name).write_text("first")
    install_skills(ws, source)
    local = (ws.root / skill).parent / "references"
    (local / "edited.md").write_text("mine")
    (local / "private.md").write_text("first")
    record = ws.root / ".agents/skills/.clipflow.json"
    known = json.loads(record.read_text())
    old = (local / "old.md").relative_to(ws.root).as_posix()
    (ws.root / "notes.md").write_text("first")
    known["notes.md"] = known[old]
    record.write_text(json.dumps(known))
    shutil.rmtree(refs)
    assert install_skills(ws, source) == []
    assert not (local / "old.md").exists()
    assert old not in json.loads(record.read_text())
    assert (local / "edited.md").read_text() == "mine"
    assert (local / "private.md").read_text() == "first"
    assert (ws.root / "notes.md").read_text() == "first"


def test_concurrent_clients_install_once_and_keep_the_update_record(ws, source):
    with ThreadPoolExecutor(max_workers=3) as clients:
        writes = list(clients.map(lambda _: install_skills(ws, source), range(3)))
    assert sorted(map(len, writes)) == [0, 0, 6]
    (source / SKILL).write_text("second")
    assert install_skills(ws, source) == [SKILL]


def test_update_keeps_what_the_user_changed_or_deleted(ws, source):
    install_skills(ws, source)
    (ws.root / "AGENTS.md").write_text("mine", encoding="utf8")
    (ws.root / CLAUDE_SKILL).unlink()
    for file in source.rglob("*.md"):
        file.write_text("second", encoding="utf8")
    assert install_skills(ws, source) == [SKILL]
    assert (ws.root / SKILL).read_text(encoding="utf8") == "second"
    assert (ws.root / "AGENTS.md").read_text(encoding="utf8") == "mine"


@pytest.mark.parametrize("state", ["original", "edited", "deleted"])
def test_index_upgrade_respects_project_changes(ws, source, monkeypatch, state):
    template = source / "template.md"
    template.write_text("first")
    monkeypatch.setattr("clipflow.setup.project_skills.INDEX", template)
    install_skills(ws, source)
    index = ws.root / "INDEX.md"
    if state == "edited":
        index.write_text("mine")
    elif state == "deleted":
        index.unlink()
    template.write_text("second")
    assert install_skills(ws, source) == (["INDEX.md"] if state == "original" else [])
    if state == "deleted":
        assert not index.exists()
    else:
        assert index.read_text() == ("mine" if state == "edited" else "second")


def test_existing_instructions_stay(ws, source):
    (ws.root / "INDEX.md").write_text("local", encoding="utf8")
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        (ws.root / name).write_text("mine", encoding="utf8")
    install_skills(ws, source)
    assert (ws.root / "INDEX.md").read_text(encoding="utf8") == "local"
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        assert (ws.root / name).read_text(encoding="utf8") == "mine"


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
    assert (ws.root / ".agents/skills/clipflow-picture/references/effect-controls.md").is_file()
    examples = ".agents/skills/clipflow-editing/references/python.md"
    assert f"]({examples})" in (ws.root / "INDEX.md").read_text(encoding="utf8")
    assert (ws.root / examples).is_file()
    assert (ws.root / "AGENTS.md").read_bytes() == INSTRUCTIONS.read_bytes()
    performance = ws.root / PERFORMANCE
    text = performance.read_text(encoding="utf8")
    for name in ("python-rendering", "effect-performance"):
        link = f"references/{name}.md"
        assert f"]({link})" in text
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


def test_every_named_skill_is_shipped():
    text = INSTRUCTIONS.read_text(encoding="utf8")
    names = {path.parent.name for path in (SOURCE / ".agents/skills").glob("clipflow-*/SKILL.md")}
    assert names and all(f"`{name}`" in text for name in names)
