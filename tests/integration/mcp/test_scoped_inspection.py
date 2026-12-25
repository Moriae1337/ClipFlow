"""Verify the optional inspection surface and its default-off compatibility."""

import asyncio
import json
from unittest.mock import Mock

import pytest

from clipflow.agent.jobs import EditJobs
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError

from tests.integration.mcp.test_iteration_tools import make_media


def call(server, name, **args):
    return asyncio.run(server.call_tool(name, args))


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SCOPED_INSPECTION", "1")
    (tmp_path / "input").mkdir()
    jobs = EditJobs(Workspace(tmp_path))
    try:
        yield create_server(jobs), jobs
    finally:
        jobs.close()


@pytest.mark.parametrize("path", [
    "../x.mp4", "input/../x.mp4", "/input/x.mp4", "C:/x.mp4", "//host/input/x.mp4",
    "https://example.org/x.mp4", "input/x.mp4:stream", "shared:sfx/file.wav",
    "input/CON.mp4", "input\\x.mp4", "settings.json",
])
def test_reject_nonlocal_and_unscoped_paths(scoped, path):
    server, _ = scoped
    with pytest.raises(ToolError, match="Use input"):
        call(server, "inspect_media", path=path, action="frames", options={"timestamps": [0]})


def test_absolute_workspace_paths_keep_every_check(scoped, tmp_path):
    server, _ = scoped
    make_media(tmp_path / "input")
    video = next((tmp_path / "input").glob("*.mp4"))
    reply = call(server, "inspect_media", path=str(video), action="frames", options={"timestamps": [0]})
    assert any(part.type == "image" for part in reply)
    (tmp_path / "private.mp4").write_bytes(video.read_bytes())
    for path in (tmp_path / "private.mp4", tmp_path.parent / "x.mp4", tmp_path / "input/../private.mp4"):
        with pytest.raises(ToolError, match="Use input"):
            call(server, "inspect_media", path=str(path), action="frames", options={"timestamps": [0]})


def test_catalog_requires_prepared_media(scoped, tmp_path):
    server, jobs = scoped
    audio = tmp_path / "input/a.wav"
    audio.touch()
    args = dict(action="song", path="input/a.wav")
    folder = jobs._song_dir(audio)
    with pytest.raises(ToolError, match="inspect_music"):
        call(server, "inspect_catalog", **args)
    assert not folder.exists()
    folder.mkdir(parents=True)
    song = dict(duration=2, bpm=90, energy=[], chapters=[])
    (folder / "song.json").write_text(json.dumps(dict(song, music="private.json")))
    assert json.loads(call(server, "inspect_catalog", **args)[0].text) == song
    jobs.workspace.catalog = Mock(return_value=tmp_path / "missing.sqlite3")
    with pytest.raises(ToolError, match="inspect_scene"):
        call(server, "inspect_catalog", action="shots", path="input/a.wav", options=dict(start=0, end=2))
    assert not jobs.workspace.catalog().exists()


def test_media_equivalence(scoped, tmp_path):
    server, _ = scoped
    make_media(tmp_path / "input")
    path = "input/media.mp4"
    for action, options in [
        ("frames", dict(timestamps=[0.5, 1.5])),
        ("listen", dict(ranges=[[0, 0.5], [1, 1.5]])),
        ("measure", dict(start=0, end=1)),
        ("sync", dict(ranges=[[0, 0.5], [1, 1.5]], frames=2)),
    ]:
        key = "video" if action in ("frames", "sync") else "path"
        old = call(server, "review_edit", action=action, options={key: path, **options})
        new = call(server, "inspect_media", action=action, path=path, options=options)
        assert new == old


def test_batch_catalog_validates_before_reading(scoped, tmp_path):
    server, jobs = scoped
    source = tmp_path / "input/a.mp4"
    source.touch()
    jobs.workspace.catalog = Mock(return_value=source)
    jobs.find_lines = Mock(side_effect=lambda path, start, end: {"range": [start, end]})
    args = dict(path="input/a.mp4", action="lines")
    with pytest.raises(ToolError):
        call(server, "inspect_catalog", **args, options=dict(ranges=[[0, 1], [1, 125]]))
    jobs.find_lines.assert_not_called()
    result = call(server, "inspect_catalog", **args, options=dict(ranges=[[4, 6], [0, 1]]))
    assert json.loads(result[0].text)["windows"] == [{"range": [4, 6]}, {"range": [0, 1]}]


def test_hardlink_rejected(scoped, tmp_path):
    server, _ = scoped
    private = tmp_path / "private.mp4"
    private.touch()
    (tmp_path / "input/a.mp4").hardlink_to(private)
    with pytest.raises(ToolError, match="without links"):
        call(server, "inspect_media", path="input/a.mp4", action="listen", options=dict(start=0, duration=1))


def test_measure_ranges_matches_single_reports_with_one_full_pass(scoped, tmp_path, monkeypatch):
    from clipflow.sound import sound_review as audio_review

    server, _ = scoped
    make_media(tmp_path / "input")
    args = dict(path="input/media.mp4", action="measure")
    spans = [[1, 1.5], [0, 0.5], [0, 0.5]]
    expected = [json.loads(call(server, "inspect_media", **args, options=dict(start=a, end=b))[0].text)
                for a, b in spans]
    measure = Mock(wraps=audio_review.measure_mix)
    monkeypatch.setattr(audio_review, "measure_mix", measure)
    parts = call(server, "inspect_media", **args, options=dict(ranges=spans))
    assert [json.loads(part.text) for part in parts] == expected
    measure.assert_called_once()


def test_measure_validates_entire_batch_before_reading(scoped, tmp_path, monkeypatch):
    from clipflow.sound import sound_review as audio_review

    server, _ = scoped
    (tmp_path / "input/a.mp4").touch()
    decode = Mock()
    monkeypatch.setattr(audio_review, "decode_window", decode)
    for spans in ([], [[0, 1], [1, 32]], [[1]], [[0, 2]] * 4, [[1, 0]]):
        with pytest.raises(ToolError):
            call(server, "inspect_media", path="input/a.mp4", action="measure", options=dict(ranges=spans))
    decode.assert_not_called()


def test_measure_rejects_changed_media(scoped, tmp_path, monkeypatch):
    from clipflow.sound import sound_review as audio_review

    server, _ = scoped
    source = tmp_path / "input/a.mp4"
    source.touch()

    def changed(*args):
        source.write_bytes(b"changed")
        return None, {"target": {"full_file": {}}}

    monkeypatch.setattr(audio_review, "_window_report", changed)
    with pytest.raises(ToolError, match="Audio changed"):
        call(server, "inspect_media", path="input/a.mp4", action="measure", options=dict(ranges=[[0, 1]]))


def test_shots_with_lines_share_one_revision_per_request(scoped, tmp_path, monkeypatch):
    from clipflow.core.contracts.media import CandidateSegment
    from clipflow.core.contracts.sound.speech import SpeechAnalysis
    from clipflow.editing.review import source_look
    from clipflow.source.catalog import catalog_cache
    from clipflow.source.catalog.catalog_store import SourceCatalog
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    server, jobs = scoped
    video = tmp_path / "input/a.mp4"
    video.write_bytes(b"source")
    candidates = [CandidateSegment(asset_id="source", file_path=str(video), source_start=i, source_end=i + 1)
                  for i in range(3)]
    with SourceCatalog(jobs.workspace.catalog()) as store:
        store.import_source(video, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
    fingerprint = Mock(wraps=catalog_cache.fingerprint_source)
    monkeypatch.setattr(catalog_cache, "fingerprint_source", fingerprint)
    monkeypatch.setattr(source_look, "muted_spans", lambda path: [])
    transcript = Mock(return_value=("id", SpeechAnalysis(file_path=str(video), duration=3, segments=[])))
    monkeypatch.setattr(source_look, "transcript_snapshot", transcript)
    args = dict(path="input/a.mp4", action="shots")
    spans = [[2, 3], [0, 1], [2, 3]]
    for count in (1, 2):
        result = call(server, "inspect_catalog", **args, options=dict(ranges=spans, include_lines=True))
        rows = json.loads(result[0].text)["windows"]
        assert [row["range"] for row in rows] == spans
        assert all(row["lines"] == [] and row["shots"] for row in rows)
        assert fingerprint.call_count == transcript.call_count == count


def test_combined_catalog_checks_speech_limits_before_reading(scoped, tmp_path):
    server, jobs = scoped
    (tmp_path / "input/a.mp4").touch()
    jobs.look_source = Mock()
    for options in (dict(ranges=[[0, 1], [0, 121]], include_lines=True),
                    dict(start=0, end=1, include_lines="true")):
        with pytest.raises(ToolError):
            call(server, "inspect_catalog", path="input/a.mp4", action="shots", options=options)
    jobs.look_source.assert_not_called()


def test_inspection_batch_rejects_source_replacement_and_resets(tmp_path, monkeypatch):
    from clipflow.editing.dialogue import line_placement
    from clipflow.editing.review import source_look

    video = tmp_path / "source.mp4"
    video.write_bytes(b"first")
    monkeypatch.setattr(source_look, "transcript_snapshot", lambda *args: ("id", None))
    with pytest.raises(ValueError, match="Source changed"):
        with source_look.inspection_batch(shots=False):
            with pytest.raises(ValueError, match="no transcript"):
                line_placement.find_lines(video, 0, 1, catalog=tmp_path / "catalog.sqlite3")
            video.write_bytes(b"replacement")
    assert source_look.inspection_state.get() is None


def test_listening_reaches_the_shared_library_and_nothing_beside_it(scoped, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    server, _ = scoped
    library = tmp_path / "sfx"
    library.mkdir()
    sf.write(library / "hit.wav", np.full((48000, 2), 0.25), 48000)
    monkeypatch.setattr("clipflow.core.workspace.asset_directory", lambda kind: library)
    reply = call(server, "inspect_media", action="listen", path="shared:sfx/hit.wav", options={"start": 0, "end": 0.5})
    assert [item.type for item in reply][-1] == "audio" and len(reply[-1].data) > 1000
    for path in ("shared:sfx/../secret.wav", "shared:sfx/missing.wav"):
        with pytest.raises(ToolError):
            call(server, "inspect_media", action="listen", path=path, options={"start": 0, "end": 1})


def test_path_inside_options_passes_the_same_checks(scoped):
    server, _ = scoped
    for name, action in (("inspect_media", "frames"), ("inspect_catalog", "shots")):
        with pytest.raises(ToolError, match="input/"):
            call(server, name, action=action, options={"path": "../x.mp4", "timestamps": [0]})
        with pytest.raises(ToolError, match="Give path beside action"):
            call(server, name, action=action, options={"timestamps": [0]})


def test_catalog_waits_for_shots_that_are_still_preparing(scoped, tmp_path, monkeypatch):
    server, jobs = scoped
    (tmp_path / "input/a.mp4").touch()
    monkeypatch.setattr("clipflow.agent.mcp.tools.scoped_inspection._local", lambda ws, name: name)
    monkeypatch.setattr(jobs, "is_preparing", lambda source: True)
    monkeypatch.setattr(jobs, "prepare_source", Mock(return_value={"state": "preparing"}))
    jobs.workspace.catalog().parent.mkdir(parents=True, exist_ok=True)
    jobs.workspace.catalog().touch()
    result = call(server, "inspect_catalog", action="shots", path="input/a.mp4", options={"start": 0, "end": 1})
    assert json.loads(result[0].text) == {"state": "preparing"}
    jobs.prepare_source.assert_called_once_with("input/a.mp4", wait_seconds=90, until_shots=True)
