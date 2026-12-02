import pytest

from clipflow.application.editing.attempts import REPEATED, ask_until_usable


class Model:
    def __init__(self, *answers):
        self.answers, self.hints = list(answers), []

    def __call__(self, hint):
        self.hints.append(hint)
        return self.answers[len(self.hints) - 1]


def check(raw):
    """Answers are ``'ok'``, ``'bad'`` or ``'part:N'`` (usable with N problems)."""
    if raw == "ok":
        return raw, []
    if raw.startswith("part:"):
        return raw, [f"problem {i}" for i in range(int(raw[5:]))]
    raise ValueError(f"{raw} is broken")


def test_a_clean_first_answer_asks_once():
    model = Model("ok")
    assert ask_until_usable(model, check) == ("ok", [dict(attempt=0, problems=[], usable=True)])
    assert model.hints == [None]


def test_problems_go_back_to_the_model_until_an_answer_is_clean():
    model = Model("bad1", "bad2", "ok")
    result, log = ask_until_usable(model, check)
    assert result == "ok" and len(log) == 3
    assert model.hints[1:] == ["Problems: bad1 is broken", "Problems: bad2 is broken"]


def test_the_usable_answer_with_fewest_problems_wins():
    result, log = ask_until_usable(Model("part:2", "part:1", "part:3"), check)
    assert result == "part:1" and [e["usable"] for e in log] == [True, True, True]


def test_the_fallback_builds_a_result_when_nothing_is_usable():
    logs = []
    result, log = ask_until_usable(Model("bad", "bad", "bad"), check, fallback=lambda log: logs.append(log) or "draft")
    assert result == "draft" and logs == [log] and not any(e["usable"] for e in log)


def test_nothing_usable_and_no_fallback_raises_the_last_problem():
    with pytest.raises(ValueError, match="third is broken"):
        ask_until_usable(Model("first", "second", "third"), check)


def test_a_repeated_answer_is_named_in_the_hint():
    model = Model("bad", "bad", "ok")
    ask_until_usable(model, check)
    assert not model.hints[1].startswith(REPEATED) and model.hints[2].startswith(REPEATED)


def test_an_unusable_answer_without_a_reason_still_explains_itself():
    with pytest.raises(ValueError, match="not usable"):
        ask_until_usable(Model("x"), lambda raw: (None, []), attempts=1)


def test_no_more_answers_keeps_the_best_so_far_or_the_fallback():
    # The request budget ran out on a re-ask: use what came, never fail for that alone.
    result, log = ask_until_usable(Model("part:2", None), check)
    assert result == "part:2" and len(log) == 1
    result, _ = ask_until_usable(Model("bad", None), check, fallback=lambda log: "draft")
    assert result == "draft"
