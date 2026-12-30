import os

from clipflow.live import activity
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import publish
from clipflow.live.review import descriptions
from clipflow.live.review.reasons import mentioned_seconds, steps
from tests.helpers.evidence import minimal_mp4


def test_times_preserve_order_without_mistaking_frame_numbers_for_seconds():
    assert mentioned_seconds("Profiles at 2 and 29.5 seconds. Another cue at 2.0.") == [2.0, 29.5]
    assert mentioned_seconds("Inspected at 0, 81 and 162.") == []


def test_replay_uses_the_published_description_and_latest_revision(tmp_path):
    folder = tmp_path / "output/live"
    render = tmp_path / "first.mp4"
    render.write_bytes(minimal_mp4(b"first"))
    why = "Recut the fight at 1.5 and 3 seconds for a faster hit."
    first = publish(render, folder, why=why)
    key = revision_key(first)
    activity.mark(folder, key, 2.5, "edit_visuals.segment", "Foreground mask")
    assert steps(folder) == [dict(version=key, text=why, seconds=[1.5, 3.0], notes=[])]
    revised = "Cut to the reaction at 2.0-4.5s to hold on the face."
    descriptions.describe(first, revised)
    assert steps(folder) == [dict(version=key, text=revised, seconds=[2.0, 4.5], notes=[])]


def test_versions_awaiting_a_description_keep_their_order_and_last_cue(tmp_path):
    folder = tmp_path / "output/live"
    assert steps(folder) == []
    folder.mkdir(parents=True)
    first = folder / "First-tmpa.mp4"
    second = folder / "Red_Dust-tmpb.mp4"
    first.write_bytes(minimal_mp4(b"one"))
    second.write_bytes(minimal_mp4(b"two"))
    os.utime(second, ns=(first.stat().st_mtime_ns + 10**9,) * 2)
    activity.mark(folder, revision_key(second), 2.5, "edit_visuals.segment", "red dust over the face")
    start, end = steps(folder)
    assert start == dict(version=revision_key(first), text="", seconds=[], notes=[])
    assert end["version"] == revision_key(second) and end["seconds"] == [2.5]
    assert "Red_Dust" in end["text"] and "red dust over the face" in end["text"]
    assert descriptions.undescribed(tmp_path, since=0) == [first, second]
