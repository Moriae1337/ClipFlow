"""Remember the user's taste between projects as a few short rules in one readable file."""

import os
import re
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Optional

from clipflow.core.files import file_lock, move_settled
from clipflow.core.paths import data_root
from clipflow.setup import settings

FILE = "memory.md"
# The agent rereads every rule at each step of an edit, and a long list hides the rules that matter.
MAX_RULES = 20
MAX_RULE_CHARS = 200
WRITE_WAIT_SECONDS = 5
_HEADER = "# What I like in every edit\n\nOne short rule per line, starting with a dash. You can edit this file yourself.\n\n"
# People also write "1." or paste a typed bullet, and a rule that silently does nothing is worse than a loose format.
_ITEM = re.compile(r"^\s*(?:[-*+\u2022\u2013\u2014]|\d{1,2}[.)])\s+(.*\S)\s*$")
_DIVIDER = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")


def _path() -> Optional[Path]:
    root = data_root()
    return root / FILE if root else None


def memory_file() -> Optional[Path]:
    """Return the shared memory file, or `None` without a global folder or while memory is turned off."""
    # Read the setting now, so a running agent follows the switch in the player without a restart.
    return None if settings.current("CLIPFLOW_MEMORY") == "0" else _path()


def _lines(path: Path) -> list[str]:
    # Notepad may save a byte order mark.
    return path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []


def _parse(lines: list[str]) -> list[tuple[str, int, int]]:
    """Return each rule with the range of lines it takes; an indented line continues the rule above it."""
    found: list[tuple[str, int, int]] = []
    for index, line in enumerate(lines):
        if _DIVIDER.match(line):
            continue
        if match := _ITEM.match(line):
            found.append((match[1], index, index + 1))
        elif found and found[-1][2] == index and line[:1].isspace() and line.strip():
            text, start, _ = found[-1]
            found[-1] = (f"{text} {line.strip()}", start, index + 1)
    return found


def _rules(lines: list[str]) -> list[str]:
    return [text for text, _, _ in _parse(lines)]


def _cut(rule: str) -> str:
    return rule[:MAX_RULE_CHARS].rstrip()


def describe() -> dict:
    """Describe the saved rules for the player, also while memory is off.

    Returns:
        `rules`, their `limit`, the `file`, an `error` when it is unreadable and a `warning` when the
        agent gets only a part.
    """
    path = _path()
    try:
        rules, error = _rules(_lines(path)) if path else [], ""
    except UnicodeError:
        rules, error = [], "The file could not be read. Save it as UTF-8."
    except OSError:
        rules, error = [], "The file could not be read."
    warning = ""
    if len(rules) > MAX_RULES:
        warning = f"The agent gets only the first {MAX_RULES} rules."
    elif any(len(rule) > MAX_RULE_CHARS for rule in rules):
        warning = f"The agent gets only the first {MAX_RULE_CHARS} characters of a rule."
    return dict(rules=rules, limit=MAX_RULES, file=str(path or ""), error=error, warning=warning)


def open_file() -> str:
    """Return the path of the memory file, first creating one with only its heading if it is missing.

    Raises:
        ValueError: No global folder is chosen.
    """
    path = _path()
    if path is None:
        raise ValueError("Choose the Global folder first.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_HEADER, encoding="utf-8")
    return str(path)


def report() -> dict:
    """Return the rules an agent gets at the start of a session.

    Returns:
        `user_rules` and `about_rules`, or an empty dictionary while memory is off.
    """
    try:
        path = memory_file()
        rules = _rules(_lines(path)) if path else []
    except (OSError, ValueError):
        return {"user_rules": [], "about_rules": "The saved rules in memory.md could not be read. Tell the user."}
    if path is None:
        return {}
    about = (
        "The brief wins, then a chosen style, then the user's rules. If a request contradicts a rule, follow the request "
        "and ask after delivery whether to change the rule. After delivery propose at most two rules that suit any video, "
        "if the user repeated a correction or named a lasting preference. Save with review_edit.workflow op=remember only "
        "after they agree. Do it right away if they ask to remember, change or forget a rule."
    )
    if len(rules) > MAX_RULES:
        about = f"{len(rules) - MAX_RULES} more rules in memory.md are not shown. Ask the user to shorten the list. {about}"
    return {"user_rules": [_cut(rule) for rule in rules[:MAX_RULES]], "about_rules": about}


@contextmanager
def _writing(path: Path):
    """Let one agent at a time change the file, so two saves do not lose a rule.

    Raises:
        ValueError: Another agent kept the file for `WRITE_WAIT_SECONDS`.
    """
    limit = time.monotonic() + WRITE_WAIT_SECONDS
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(file_lock(path.parent / "cache" / FILE, "write"))
                break
            except RuntimeError as error:
                if time.monotonic() >= limit:
                    raise ValueError("Another agent is saving a rule. Try again.") from error
                time.sleep(0.02)
        yield


def remember(rule: Optional[str] = None, replace: Optional[str] = None) -> dict:
    """Add, replace or remove one rule, keeping the user's other lines as they are.

    Args:
        rule: New rule, or `None` to only remove `replace`.
        replace: Text of a saved rule, as `report` or this function returned it.

    Returns:
        All saved `rules` and how many more fit as `free`. Without arguments nothing is written.

    Raises:
        ValueError: Memory is off, the rule is already saved, `replace` is unknown or the list is full.
    """
    path = memory_file()
    if path is None:
        raise ValueError("Memory is off. The user can turn it on in the player's Settings, where it also needs the Global folder.")
    if rule is None and replace is None:
        return _summary(_lines(path))
    with _writing(path):
        return _change(path, rule, replace)


def _summary(lines: list[str]) -> dict:
    rules = _rules(lines)
    return dict(rules=rules, free=max(0, MAX_RULES - len(rules)))


def _change(path: Path, rule: Optional[str], replace: Optional[str]) -> dict:
    """Write one change that `remember` checked for access, and return the new summary."""
    lines = _lines(path)
    found = _parse(lines)
    rules = [text for text, _, _ in found]
    # The agent may have seen a long rule cut to its first characters.
    old = [item for item in found if replace is not None and replace.strip() in (item[0], _cut(item[0]))]
    if replace is not None and not old:
        raise ValueError(f"No saved rule reads exactly like that. Saved rules: {rules}")
    if rule is not None:
        rule = " ".join(rule.split()).lstrip("-* ")
        if not rule or len(rule) > MAX_RULE_CHARS:
            raise ValueError(f"Write one rule of 1 to {MAX_RULE_CHARS} characters.")
        others = [item[0] for item in found if item not in old]
        if any(rule.casefold() == saved.casefold() for saved in others):
            raise ValueError("This rule is already saved.")
        if not old and len(rules) >= MAX_RULES:
            raise ValueError(f"Memory holds {MAX_RULES} rules. Ask the user which one to replace. Saved rules: {rules}")
    if not old:
        lines = [*(lines or _HEADER.splitlines()), f"- {rule}"]
    # A rule written twice by hand goes completely. From the end, so earlier line numbers stay valid.
    for index, (_, start, end) in reversed(list(enumerate(old))):
        lines[start:end] = [f"- {rule}"] if rule and index == 0 else []
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".part")
    staging.write_text("\n".join(lines) + "\n", encoding="utf-8")
    move_settled(os.replace, staging, path)
    return _summary(lines)
