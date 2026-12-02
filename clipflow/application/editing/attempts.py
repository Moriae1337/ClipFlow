"""Ask a model again with feedback, repair what code can, and keep the best answer seen."""

from typing import Any, Callable, Optional


def answer_check(validate: Callable[[str], Any]) -> Callable[[str], list[str]]:
    """Turn a validator that raises ``ValueError`` into a submit-time problems finder."""

    def check(raw: str) -> list[str]:
        try:
            validate(raw)
        except ValueError as error:
            return [str(error)]
        return []

    return check


REPEATED = "Your answer repeats one that was already rejected; change what the problems name."


def ask_until_usable(
    ask: Callable[[Optional[str]], str],
    check: Callable[[str], tuple[Any, list[str]]],
    *,
    attempts: int = 3,
    fallback: Optional[Callable[[list[dict]], Any]] = None,
) -> tuple[Any, list[dict]]:
    """Ask up to ``attempts`` times; return the first clean answer, else the best usable one.

    :param ask: Returns a raw answer for a repair hint (``None`` first); the caller caches each hint.
        Returning ``None`` stops asking, e.g. when the request budget is spent.
    :param check: Returns ``(result, problems)``: the repaired answer or ``None``, and what is still
        wrong (empty when clean). A ``ValueError`` counts as an unusable answer.
    :param fallback: Builds a result from the attempt log when no answer was usable.
    :returns: ``(result, log)``; each entry has ``attempt``, ``problems`` and ``usable``.
    :raises ValueError: The last problem, when nothing was usable and no fallback is given.
    """
    best, log, seen, hint = None, [], set(), None
    for attempt in range(attempts):
        raw = ask(hint)  # Budget, timeout and cancellation propagate: the job pauses or stops as today.
        if raw is None:  # No budget for another answer: use what came so far.
            break
        try:
            result, problems = check(raw)
        except ValueError as error:
            result, problems = None, [str(error)]
        if result is None and not problems:
            problems = ["The answer is not usable."]
        log.append(dict(attempt=attempt, problems=problems, usable=result is not None))
        if result is not None and not problems:
            return result, log
        if result is not None and (best is None or len(problems) < len(best[1])):
            best = (result, problems)
        hint = (REPEATED + " " if raw in seen else "") + "Problems: " + "; ".join(problems)
        seen.add(raw)
    if best is not None:
        return best[0], log
    if fallback is not None:
        return fallback(log), log
    raise ValueError(log[-1]["problems"][-1] if log else "No answer was given")
