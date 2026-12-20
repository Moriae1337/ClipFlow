import json
import sqlite3

from clipflow.application.live_activity import link_snapshot, revision_key
from clipflow.application.live_reasons import reasons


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
        snapshot.write_bytes(name.encode())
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
    from clipflow.application.live_reasons import steps

    folder = tmp_path / "output/live"
    folder.mkdir(parents=True)
    render = tmp_path / "output/mcp/one/preview.mp4"
    render.parent.mkdir(parents=True)
    render.write_bytes(b"one")
    snapshot = folder / "one.mp4"
    snapshot.write_bytes(b"one")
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


def test_mentioned_seconds_skip_bare_frame_numbers():
    from clipflow.application.live_reasons import mentioned_seconds

    assert mentioned_seconds("Inspected at 0, 81, 162 and 305.") == []
    assert mentioned_seconds("At 12.92 and again at 3s, then at 2 to 4 seconds, at 12.92.") == [12.92, 3.0, 2.0, 4.0]
