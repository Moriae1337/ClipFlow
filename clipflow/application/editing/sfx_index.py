"""Plan incremental updates to local sound indexes."""

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class IndexChanges:
    """Describe changes between two complete sound inventories."""

    added: tuple[str, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    unchanged: tuple[str, ...]


def plan_index_changes(
    previous: Mapping[str, str],
    current: Mapping[str, str],
) -> IndexChanges:
    """Compare complete path-to-signature inventories without mutation."""
    return IndexChanges(
        added=tuple(
            path for path in current
            if path not in previous
        ),
        changed=tuple(
            path for path, signature in current.items()
            if path in previous and previous[path] != signature
        ),
        removed=tuple(
            path for path in previous
            if path not in current
        ),
        unchanged=tuple(
            path for path, signature in current.items()
            if previous.get(path) == signature
        ),
    )
