import pytest

from clipflow.setup import agent_memory


@pytest.fixture
def memory(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)
    return tmp_path / "memory.md"


def test_rules_are_added_replaced_and_removed(memory):
    assert agent_memory.report()["user_rules"] == []
    assert agent_memory.remember()["rules"] == [] and not memory.exists()
    agent_memory.remember("  Grade every\n shot. ")
    assert agent_memory.remember("- Keep lines whole.")["rules"] == ["Grade every shot.", "Keep lines whole."]
    with pytest.raises(ValueError, match="already saved"):
        agent_memory.remember("grade every shot.")
    changed = agent_memory.remember("Grade warm.", replace="Grade every shot.")
    assert changed["rules"] == ["Grade warm.", "Keep lines whole."] and changed["free"] == agent_memory.MAX_RULES - 2
    report = agent_memory.report()
    assert report["user_rules"] == ["Grade warm.", "Keep lines whole."]
    assert "ask to remember, change or forget" in report["about_rules"]
    assert agent_memory.remember(replace="Grade warm.")["rules"] == ["Keep lines whole."]
    with pytest.raises(ValueError, match="Keep lines whole"):
        agent_memory.remember("New", replace="Missing")


def test_the_users_own_lines_stay(memory):
    memory.write_text("\ufeffMy notes\n\n* Slow endings.\nplain line\n", encoding="utf-8")
    assert agent_memory.remember("Soft glow.")["rules"] == ["Slow endings.", "Soft glow."]
    assert memory.read_text(encoding="utf-8").splitlines() == ["My notes", "", "* Slow endings.", "plain line", "- Soft glow."]


def test_agents_saving_together_keep_every_rule(memory):
    from concurrent.futures import ThreadPoolExecutor

    rules = [f"Rule {i}" for i in range(12)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(agent_memory.remember, rules))
    assert sorted(agent_memory.remember()["rules"]) == sorted(rules)
