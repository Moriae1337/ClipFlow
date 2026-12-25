import json
import sqlite3

from clipflow.live.activity import link_snapshot, revision_key
from clipflow.live.reasons import reasons


def _mp4(tag: bytes) -> bytes:
    """The smallest file the Live folder accepts as a finished MP4."""
    return b"\0\0\0\x08ftyp" + b"\0\0\0\x08moov" + (8 + len(tag)).to_bytes(4, "big") + b"mdat" + tag


def _journal(root, steps, trials=()):
    path = root / "output/mcp/visual-reviews.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE edit_runs (run TEXT PRIMARY KEY, state TEXT NOT NULL)")
        db.execute("CREATE TABLE trials (seq INTEGER PRIMARY KEY, id TEXT, baseline TEXT, focus TEXT, "
                   "request TEXT, candidate_hash TEXT, verdict TEXT)")
        db.execute("INSERT INTO edit_runs VALUES (?, ?)", ("1" * 32, json.dumps(dict(history=steps))))
        for key, intent in trials:
            db.execute("INSERT INTO trials (id, baseline, focus, request, candidate_hash) VALUES (?,?,?,?,?)",
                       (key, "b", "f", json.dumps(dict(intent=intent)), "h"))


def test_reasons_follow_each_render_to_its_published_version(tmp_path):
    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    renders = []
    for name in ("one", "two"):
        render = tmp_path / f"output/mcp/{name}/preview.mp4"
        render.parent.mkdir(parents=True)
        render.write_bytes(name.encode())
        snapshot = folder / f"{name}.mp4"
        snapshot.write_bytes(_mp4(name.encode()))
        link_snapshot(render, snapshot)
        renders.append((render.relative_to(tmp_path).as_posix(), revision_key(snapshot)))
    (first, first_key), (second, second_key) = renders
    comparison = "c" * 64
    _journal(tmp_path, [
        dict(stage="story", outcome="keep", observation="Profiles bracket the turn.", before=first, after=first),
        dict(stage="color", outcome="compared", observation="The face reads at 12.9.", comparison=comparison,
             focus="Alley light", before=first, after=second),
        dict(stage="review", outcome="verified", observation="Checked 16 frames.", before=second, after=second,
             critique=[dict(note="Faces soften briefly.", check="Sharp six frames later.", frame=588)]),
        dict(stage="audio", outcome="keep", observation="Unknown file.", before="x.mp4", after="output/x.mp4"),
    ], trials=[(comparison, "Separate the face from the alley.")])
    found = reasons(folder)
    assert [i["kind"] for i in found[first_key]] == ["checked"]
    made, checked = found[second_key]
    assert made == dict(kind="made", stage="color", outcome="compared", text="The face reads at 12.9.",
                        intent="Separate the face from the alley.", focus="Alley light")
    assert checked["notes"] == ["Faces soften briefly. Sharp six frames later. (F588)"]
    assert len(found) == 2  # A render that was never published is not matched.


def test_no_journal_means_no_reasons(tmp_path):
    assert reasons(tmp_path / "output/live") == {}


def test_steps_keep_every_decision_in_order_with_its_version_and_times(tmp_path):
    from clipflow.live.reasons import steps

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    render = tmp_path / "output/mcp/one/preview.mp4"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"one")
    snapshot = folder / "one.mp4"
    snapshot.write_bytes(_mp4(b"one"))
    link_snapshot(render, snapshot)
    relative = render.relative_to(tmp_path).as_posix()
    _journal(tmp_path, [
        dict(stage="story", outcome="keep", observation="Profiles at 2 and 29.5 seconds.", before=relative),
        dict(stage="audio", outcome="rendered", observation="Softer at 14.97.", before=relative, after="output/x.mp4"),
        dict(stage="review", outcome="verified", observation="Inspected at 0, 81 and 162.", before=relative,
             after=relative, critique=[dict(note="Soft.", frame=588)]),
    ])
    story, audio, review = steps(folder)
    assert (story["version"], story["seconds"], story["published"]) == (revision_key(snapshot), [2.0, 29.5], False)
    assert audio["kind"] == "made" and audio["version"] is None  # Its render was never published.
    assert review["seconds"] == [] and review["frames"] == [588] and review["run"] == 1
    # Only steps whose result was published explain a version.
    assert [i["stage"] for i in reasons(folder)[revision_key(snapshot)]] == ["review"]


def test_steps_of_a_nested_project_come_from_the_workspace_journal(tmp_path):
    from clipflow.live.reasons import steps

    project = tmp_path / "output/blind"
    folder = project / "output/live"
    folder.mkdir(parents=True)
    render = tmp_path / "output/mcp/one/preview.mp4"  # The agent's workspace is tmp_path, above the project.
    render.parent.mkdir(parents=True)
    render.write_bytes(b"one")
    snapshot = folder / "one.mp4"
    snapshot.write_bytes(_mp4(b"one"))
    link_snapshot(render, snapshot)
    published = render.relative_to(tmp_path).as_posix()
    runs = [
        dict(history=[dict(stage="story", outcome="keep", observation="Linked by its render.",
                           before=published, after=published)]),
        dict(direction=dict(live_project="output/blind"),
             history=[dict(stage="review", outcome="keep", observation="Named by live_project.",
                           before="output/elsewhere.mp4", after="output/elsewhere.mp4")]),
        dict(direction=dict(live_project="output/other"),
             history=[dict(stage="review", outcome="keep", observation="Another project.",
                           before=published, after=published)]),
        dict(history=[dict(stage="review", outcome="keep", observation="Unrelated.",
                           before="output/x.mp4", after="output/x.mp4")]),
    ]
    path = tmp_path / "output/mcp/visual-reviews.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE edit_runs (run TEXT PRIMARY KEY, state TEXT NOT NULL)")
        for index, state in enumerate(runs):
            db.execute("INSERT INTO edit_runs VALUES (?, ?)", (str(index) * 32, json.dumps(state)))
    found = steps(folder)
    assert [(s["run"], s["text"], s["version"]) for s in found] == [
        (1, "Linked by its render.", revision_key(snapshot)), (2, "Named by live_project.", None)]
    # The project's own journal comes first.
    own = project / "output/mcp/own.mp4"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"own")
    (folder / "own.mp4").write_bytes(_mp4(b"own"))
    link_snapshot(own, folder / "own.mp4")
    mine = own.relative_to(project).as_posix()
    _journal(project, [dict(stage="cut", outcome="keep", observation="Own journal.", before=mine, after=mine)])
    assert [s["text"] for s in steps(folder)][:1] == ["Own journal."]


def test_a_version_published_without_a_journal_still_gets_a_step_in_order(tmp_path):
    from clipflow.live import activity as live_activity
    from clipflow.live.reasons import steps

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    render = tmp_path / "output/mcp/one/preview.mp4"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"one")
    first = folder / "First-tmpa.mp4"
    first.write_bytes(_mp4(b"one"))
    link_snapshot(render, first)
    second = folder / "Red_Dust-tmpb.mp4"
    second.write_bytes(_mp4(b"two"))
    import os
    os.utime(second, ns=(first.stat().st_mtime_ns + 10**9,) * 2)  # Published later.
    live_activity.mark(folder, revision_key(second), 2.5, "review_edit.frames", "red dust over the face")
    relative = render.relative_to(tmp_path).as_posix()
    _journal(tmp_path, [dict(stage="review", outcome="verified", observation="Checked.", before=relative,
                             after=relative)])
    found = steps(folder)
    assert [(s["kind"], s["version"]) for s in found] == [
        ("checked", revision_key(first)), ("published", revision_key(second))]
    assert "Red_Dust" in found[1]["text"] and "red dust over the face" in found[1]["text"]
    assert found[1]["seconds"] == [2.5] and found[1]["run"] is None
    assert revision_key(second) not in reasons(folder)  # The changes panel keeps the agent's own words only.


def test_a_described_version_opens_with_its_description(tmp_path):
    from clipflow.live import descriptions as live_descriptions
    from clipflow.live.reasons import steps

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    render = tmp_path / "output/mcp/one/preview.mp4"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"one")
    snapshot = folder / "one.mp4"
    snapshot.write_bytes(_mp4(b"one"))
    link_snapshot(render, snapshot)
    live_descriptions.describe(snapshot, "Recut the fight at 1.5 and 3 seconds for a faster hit.")
    relative = render.relative_to(tmp_path).as_posix()
    _journal(tmp_path, [dict(stage="review", outcome="verified", observation="Checked.", before=relative,
                             after=relative)])
    described, checked = steps(folder)
    assert (described["kind"], described["outcome"], described["seconds"]) == ("published", "described", [1.5, 3.0])
    assert checked["text"] == "Checked."
