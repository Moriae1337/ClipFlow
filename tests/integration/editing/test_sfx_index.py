"""Verify incremental sound inventory decisions."""

from clipflow.application.editing.sfx_index import (
    IndexChanges,
    plan_index_changes,
)


def test_incremental_changes():
    previous = {
        "wind.wav": "a",
        "steps.wav": "b",
        "old.wav": "c",
    }
    current = {
        "wind.wav": "a",
        "steps.wav": "updated",
        "door.wav": "d",
    }

    assert plan_index_changes(previous, current) == IndexChanges(
        added=("door.wav",),
        changed=("steps.wav",),
        removed=("old.wav",),
        unchanged=("wind.wav",),
    )


def test_empty_inventory():
    assert plan_index_changes({}, {}) == IndexChanges(
        added=(),
        changed=(),
        removed=(),
        unchanged=(),
    )


def test_rename_preserves_input_inventories():
    previous = {"old.wav": "a"}
    current = {"new.wav": "a"}

    changes = plan_index_changes(previous, current)

    assert changes.added == ("new.wav",)
    assert changes.removed == ("old.wav",)
    assert previous == {"old.wav": "a"}
    assert current == {"new.wav": "a"}
