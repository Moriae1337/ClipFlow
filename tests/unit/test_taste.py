"""The user's taste rules survive between projects, stay short and never change without a clear request."""

import pytest

from clipflow.setup import settings, taste


@pytest.fixture
def memory(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.delenv("CLIPFLOW_MEMORY", raising=False)
    return tmp_path / "memory.md"


def test_rules_are_added_replaced_and_removed(memory):
    assert taste.report()["user_rules"] == []
    assert taste.remember()["rules"] == [] and not memory.exists()
    taste.remember("  Grade every\n shot. ")
    assert taste.remember("- Keep lines whole.")["rules"] == ["Grade every shot.", "Keep lines whole."]
    with pytest.raises(ValueError, match="already saved"):
        taste.remember("grade every shot.")
    changed = taste.remember("Grade warm.", replace="Grade every shot.")
    assert changed["rules"] == ["Grade warm.", "Keep lines whole."] and changed["free"] == taste.MAX_RULES - 2
    report = taste.report()
    assert report["user_rules"] == ["Grade warm.", "Keep lines whole."]
    assert "ask to remember, change or forget" in report["about_rules"]
    assert taste.remember(replace="Grade warm.")["rules"] == ["Keep lines whole."]
    with pytest.raises(ValueError, match="Keep lines whole"):
        taste.remember("New", replace="Missing")


def test_the_users_own_lines_stay(memory):
    memory.write_text("\ufeffMy notes\n\n* Slow endings.\nplain line\n", encoding="utf-8")
    assert taste.remember("Soft glow.")["rules"] == ["Slow endings.", "Soft glow."]
    assert memory.read_text(encoding="utf-8").splitlines() == ["My notes", "", "* Slow endings.", "plain line", "- Soft glow."]


def test_a_full_list_needs_a_choice(memory):
    memory.write_text("".join(f"- Rule {i}\n" for i in range(taste.MAX_RULES)))
    with pytest.raises(ValueError, match="which one to replace"):
        taste.remember("One more")
    assert taste.remember("One more", replace="Rule 3")["free"] == 0
    memory.write_text("".join(f"- Rule {i}\n" for i in range(taste.MAX_RULES + 2)))
    report = taste.report()
    assert len(report["user_rules"]) == taste.MAX_RULES and "2 more rules" in report["about_rules"]


def test_memory_can_be_off_or_broken(memory, monkeypatch):
    memory.write_bytes(b"- \xff\xfe")
    assert "could not be read" in taste.report()["about_rules"]
    monkeypatch.setenv("CLIPFLOW_MEMORY", "0")
    assert taste.report() == {}
    with pytest.raises(ValueError, match="Memory is off"):
        taste.remember("Rule")


def test_the_player_switches_memory_without_a_restart(memory):
    assert taste.describe()["rules"] == [] and not memory.exists()
    assert taste.open_file() == str(memory) and taste.report()["user_rules"] == []
    taste.remember("Grade warm.")
    settings.save("CLIPFLOW_MEMORY", "0")
    assert taste.report() == {} and taste.describe()["rules"] == ["Grade warm."]
    settings.save("CLIPFLOW_MEMORY", "")
    assert taste.report()["user_rules"] == ["Grade warm."]
    taste.open_file()  # An existing file stays as it is.
    assert taste.describe()["rules"] == ["Grade warm."]


def test_hand_written_lists_count_and_change_as_whole_rules(memory):
    text = "Notes\n1. One\n\u2022 Two\n---\n- - -\n- Three goes\n  on here\n- One\n"
    memory.write_text(text, encoding="utf-8")
    assert taste.remember()["rules"] == ["One", "Two", "Three goes on here", "One"]
    assert taste.remember("Four", replace="Three goes on here")["rules"] == ["One", "Two", "Four", "One"]
    assert taste.remember(replace="One")["rules"] == ["Two", "Four"]
    assert memory.read_text(encoding="utf-8") == "Notes\n\u2022 Two\n---\n- - -\n- Four\n"


def test_the_player_warns_when_the_agent_gets_only_a_part(memory):
    memory.write_text("- " + "long " * 60 + "\n")
    assert "characters" in taste.describe()["warning"]
    seen = taste.report()["user_rules"][0]
    assert len(seen) < 201 and taste.remember("Short.", replace=seen)["rules"] == ["Short."]
    assert taste.describe()["warning"] == ""
    memory.write_text("".join(f"- Rule {i}\n" for i in range(taste.MAX_RULES + 1)))
    assert "first 20 rules" in taste.describe()["warning"]
    memory.write_bytes("- \u0406\n".encode("cp1251"))
    assert "UTF-8" in taste.describe()["error"]


def test_agents_saving_together_keep_every_rule(memory):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(taste.remember, [f"Rule {i}" for i in range(12)]))
    assert sorted(taste.remember()["rules"]) == sorted(f"Rule {i}" for i in range(12))
