"""Exercise synchronized review, ranged edits and warm local inference."""

import asyncio
import base64
import json
import subprocess
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest

from clipflow.application.editing import effects, vfx_catalog
from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.project import ProjectPlan
from clipflow.interfaces.mcp.compact import create_compact_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def call(server, tool, action, **options):
    return asyncio.run(server.call_tool(tool, dict(action=action, options=options)))


@pytest.fixture
def server(tmp_path):
    return create_compact_server(EditJobs(Workspace(tmp_path)))


def make_plan(tmp_path):
    plan = ProjectPlan(width=160, height=90, fps=24, edit=dict(
        music_path="media.mp4", music_start=0.25, music_end=1.75,
        clips=[dict(asset_path="media.mp4", source_start=i / 2, source_end=(i + 1) / 2,
                    timeline_start=0.25 + i / 2, timeline_end=0.75 + i / 2) for i in range(3)],
        dialogue_overlays=[dict(asset_path="media.mp4", source_start=0, source_end=0.2, timeline_start=0.75)],
    ))
    (tmp_path / "project.json").write_text(plan.model_dump_json())
    return plan


def make_media(tmp_path):
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "color=black:s=160x90:r=24:d=2,drawbox=color=white:t=fill:enable='gte(t,1)'",
        "-f", "lavfi", "-i", "sine=f=880:d=2,volume=0:enable='lt(t,1)'",
        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-c:a", "aac", str(tmp_path / "media.mp4"),
    ], check=True)


def test_sync_native_clock_and_sampled_fallback(tmp_path, server):
    av = pytest.importorskip("av")
    make_media(tmp_path)
    args = dict(video="media.mp4", start=0.5, end=1.5, frames=4)
    samples = call(server, "review_edit", "sync", **args)
    assert {p.type for p in samples} == {"text", "image", "audio"}
    native = call(server, "review_edit", "sync", native=True, **args)[-1].resource
    assert native.mimeType == "video/mp4"
    movie = tmp_path / "native.mp4"
    movie.write_bytes(base64.b64decode(native.blob))
    with av.open(str(movie)) as media:
        flash = next(f.time for f in media.decode(video=0) if f.to_ndarray(format="gray").mean() > 150)
    with av.open(str(movie)) as media:
        tone = next(f.time for f in media.decode(audio=0) if np.max(np.abs(f.to_ndarray())) > 0.03)
    assert flash == pytest.approx(0.5, abs=1/24)
    assert abs(flash - tone) < 1 / 24
    with pytest.raises(ToolError):
        call(server, "review_edit", "sync", video="media.mp4", start=0, end=6)


def test_sync_batch_preserves_order_and_profiles_without_media(tmp_path, server, monkeypatch):
    make_media(tmp_path)
    log = tmp_path / "profile.jsonl"
    monkeypatch.setenv("CLIPFLOW_PROFILE", str(log))
    args = dict(video="media.mp4", frames=2, ranges=[[1, 1.5], [0, 0.5]])
    parts = call(server, "review_edit", "sync", **args)
    windows = [json.loads(p.text)["seconds"] for p in parts if p.type == "text" and '"seconds"' in p.text
               and "evidence" in p.text]
    assert windows == args["ranges"]
    assert [p.type for p in parts if p.type != "text"] == ["image", "audio"] * 2
    row = json.loads(log.read_text())
    assert row["operation"] == "review_edit.sync" and row["seconds"] > 0
    assert "media.mp4" not in log.read_text()
    for invalid in (dict(native=True), dict(end=1), dict(ranges=[[1, 0]]), dict(ranges=[[0, 1]] * 4)):
        with pytest.raises(ToolError):
            call(server, "review_edit", "sync", **{**args, **invalid})


def test_early_shot_table_does_not_wait_for_speech(tmp_path, monkeypatch):
    from threading import Event

    from clipflow.application.sources import preparation

    (tmp_path / "clip.mp4").touch()
    release = Event()
    jobs = EditJobs(Workspace(tmp_path))
    monkeypatch.setattr(preparation, "ensure_shots", lambda *_: {"shots": [{}]})

    def transcript(*args):
        assert release.wait(10)
        return {"segments": []}, "test"

    monkeypatch.setattr(preparation, "ensure_transcript", transcript)
    monkeypatch.setattr(jobs, "look_source", lambda *args, **kwargs: dict(shots=[dict(id=7)], sheets=[]))
    try:
        result = asyncio.run(create_compact_server(jobs).call_tool("inspect_scene", dict(
            video="clip.mp4", start=0, end=1, table=True, include_frames=False, wait_seconds=5
        )))
        report = json.loads(result[0].text)
        assert report["transcript"] == "preparing" and report["shots"] == [[7]]
        assert jobs.prepare_source("clip.mp4")["state"] == "preparing"
    finally:
        release.set()
        status = jobs.prepare_source("clip.mp4", wait_seconds=5)
        jobs.close()
    assert status["state"] == "done" and status["transcript"] == "ready"


def test_adaptive_voice_retains_environment_and_handles_unavailable_backup(tmp_path, server, monkeypatch):
    from clipflow import bootstrap

    (tmp_path / "voice.wav").touch()
    source = np.full((8820, 2), 0.2, dtype=np.float32)
    silent = np.zeros_like(source)
    monkeypatch.setattr(effects, "_read_audio", lambda *_: source)
    bandit, demucs = Mock(), Mock()
    monkeypatch.setattr(bootstrap, "create_effects_separator", bandit)
    monkeypatch.setattr(bootstrap, "create_dialogue_separator", demucs)
    args = dict(path="voice.wav", start=0, end=0.2, model="adaptive")

    def separate():
        return json.loads(call(server, "prepare_audio", "separate", **args)[0].text)

    bandit.return_value.stems.return_value = dict(speech=source, effects=silent)
    assert separate()["selected_stem"] == "speech"
    demucs.assert_not_called()
    assert separate()["selected_stem"] == "speech"
    bandit.return_value.stems.assert_called_once()
    source[0] = 0.3
    bandit.return_value.stems.return_value = dict(speech=silent, effects=source)
    demucs.return_value.vocals.return_value = source
    result = separate()
    assert result["selected_stem"] == "demucs_vocals" and result["environment_available"]
    assert set(result["stems"]) == {"speech", "effects", "demucs_vocals", "original"}
    demucs.return_value.vocals.side_effect = RuntimeError("offline")
    source[0] = 0.4
    fallback = separate()
    assert fallback["selected_stem"] == "speech" and fallback["failures"]["demucs"] == "offline"


def test_project_clock_maps_dialogue_song_and_mixed_audio(server, tmp_path):
    plan = make_plan(tmp_path)
    args = dict(plan="project.json", beats=[0.75], start=12, end=24)
    data = json.loads(call(server, "review_edit", "timeline", **args)[0].text)
    assert {e["kind"] for e in data["events"] if e["frame"] == 12} == {"clip", "beat", "voice"}
    raw = plan.model_dump(mode="json")
    raw["audio"] = dict(duration=1.5, tracks=[
        dict(name="bed", role="music", events=[dict(path="media.mp4", at=0.25, offset=0.5, duration=1)]),
        dict(name="line", role="voice", events=[dict(path="media.mp4", at=0.5, duration=0.25)]),
    ])
    (tmp_path / "project.json").write_text(json.dumps(raw))
    data = json.loads(call(server, "review_edit", "timeline", **args)[0].text)
    assert [(e["kind"], e["frame"]) for e in data["events"]] == [
        ("music", 6), ("clip", 12), ("beat", 12), ("voice", 12)]


def test_changed_ranges_only_and_interactive_preview(server, tmp_path):
    make_media(tmp_path)
    original = make_plan(tmp_path)
    updates = [dict(index=i, speed=0.5, source_end=i / 2 + 0.25) for i in (0, 2)]
    updates[1]["effect_stack"] = {"effects": [{"kind": "vignette"}]}
    args = dict(plan="project.json", clip_updates=updates, beats=[0.5, 1.5])
    preview = json.loads(call(server, "export_edit", "changes", **args)[0].text)
    assert preview["ranges"] == [[0, 12], [24, 36]] and not preview["previews"]
    merged = json.loads(call(server, "export_edit", "changes", handles=6, **args)[0].text)
    assert merged["ranges"] == [[0, 36]]
    result = json.loads(call(server, "export_edit", "changes", render=True, compare=True, **args)[0].text)
    for row in result["previews"]:
        assert row["qa"]["frames"] == 12 and row["qa"]["clock_ok"]
        player = tmp_path / row["player"]
        html = player.read_text(encoding="utf-8")
        assert "playbackRate" in html and '"beat"' in html and "__MARKS__" not in html
        assert (player.parent / "B.mp4").read_bytes() == (tmp_path / row["output"]).read_bytes()
        assert (player.parent / "A.mp4").read_bytes() == (tmp_path / row["baseline"]).read_bytes()
    assert ProjectPlan.model_validate_json((tmp_path / "project.json").read_bytes()) == original


def test_parallel_prep_uses_one_video_and_song(tmp_path):
    jobs = Mock(workspace=Workspace(tmp_path))
    (tmp_path / "v.mp4").touch()
    (tmp_path / "m.wav").touch()
    barrier = Barrier(2, timeout=5)

    def ready(*args, **kwargs):
        barrier.wait()
        return {"state": "done"}

    jobs.prepare_source.side_effect = jobs.look_song.side_effect = ready
    server = create_compact_server(jobs)
    args = dict(action="prepare", video="v.mp4", options=dict(music="m.wav", wait_seconds=30))
    report = asyncio.run(server.call_tool("inspect_scene", args))
    assert json.loads(report[0].text)["music"]["state"] == "done"
    jobs.prepare_source.assert_called_once_with("v.mp4", wait_seconds=30)

    jobs.prepare_source.side_effect = [{"state": "preparing"}, {"state": "preparing", "shots": 3}]
    jobs.look_song.side_effect = None
    jobs.look_song.return_value = {"state": "done"}
    jobs.look_source.return_value = {"shots": [{"id": 1}, {"id": 2}], "sheets": []}
    args["options"]["overview"] = [0, 3]
    report = asyncio.run(server.call_tool("inspect_scene", args))
    assert json.loads(report[0].text)["overview"] == {"shots": [[1], [2]], "shot_columns": ["id"]}
    jobs.look_source.assert_called_once_with("v.mp4", 0, 3, include_frames=False)
    assert jobs.prepare_source.call_args_list[1].kwargs["until_shots"] is True


def test_model_fallback_reuses_success_and_honors_explicit_selection(server, tmp_path, monkeypatch):
    from clipflow import bootstrap

    (tmp_path / "excerpt.wav").touch()
    audio = np.zeros((4410, 2), dtype=np.float32)
    monkeypatch.setattr(effects, "_read_audio", lambda *_: audio)
    missing = Mock(side_effect=RuntimeError("missing weights"))
    fallback = Mock()
    fallback.return_value.vocals.return_value = audio
    monkeypatch.setattr(bootstrap, "create_effects_separator", missing)
    monkeypatch.setattr(bootstrap, "create_dialogue_separator", fallback)
    args = dict(path="excerpt.wav", start=0, end=0.1)
    for _ in range(2):
        report = json.loads(call(server, "prepare_audio", "separate", model="auto", **args)[0].text)
        assert report["selected_model"] == "demucs" and not report["environment_available"]
        assert report["failures"] == {"bandit": "missing weights"}
    fallback.assert_called_once()
    with pytest.raises(ToolError, match="missing weights"):
        call(server, "prepare_audio", "separate", model="bandit", **args)
    fallback.return_value.vocals.side_effect = RuntimeError("second failure")
    with pytest.raises(ToolError, match="second failure"):
        call(server, "prepare_audio", "separate", model="auto", **args)


def test_vector_snapshot_invalidates_changed_documents(tmp_path, monkeypatch):
    from clipflow.catalog import encoder

    ws = Workspace(tmp_path)
    path = tmp_path / "vectors"
    monkeypatch.setattr(ws, "cache_path", lambda *_: path)
    engine = Mock(identity={"model": "fixture"}, dimension=2)
    engine.encode.side_effect = lambda docs: np.ones((len(docs), 2), dtype=np.float32)
    monkeypatch.setattr(encoder, "LocalTextEncoder", lambda: engine)
    monkeypatch.setattr(vfx_catalog, "_EMBEDDINGS", vfx_catalog.OrderedDict())
    cards = [vfx_catalog.Card(str(i), "image", "asset", f"glow {i}") for i in range(40)]
    rank = vfx_catalog.workspace_rank
    rank(ws, cards, "glow", fast=True)
    engine.encode.assert_not_called()
    first = rank(ws, cards, "glow")
    assert path.is_file() and engine.encode.call_count == 2
    vfx_catalog._EMBEDDINGS.clear()
    assert rank(ws, cards, "glow") == first
    assert engine.encode.call_count == 3
    vfx_catalog._EMBEDDINGS.clear()
    rank(ws, cards[:-1], "glow")
    assert engine.encode.call_count == 5
    path.write_bytes(b"broken")
    vfx_catalog._EMBEDDINGS.clear()
    rank(ws, cards[:-1], "glow")
    assert engine.encode.call_count == 7


def test_bandit_legacy_discovery_honors_explicit_paths(tmp_path, monkeypatch):
    from clipflow.effects.adapters import bandit

    monkeypatch.delenv("CLIPFLOW_BANDIT_DIR", raising=False)
    monkeypatch.delenv("CLIPFLOW_MODELS_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    legacy = tmp_path / "bandit"
    legacy.mkdir()
    (legacy / bandit.WEIGHTS).touch()
    monkeypatch.setattr(bandit, "DEFAULT_WEIGHTS_DIR", legacy)
    assert bandit.BanditEffectsSeparator().weights.parent == legacy
    custom = tmp_path / "custom"
    monkeypatch.setenv("CLIPFLOW_BANDIT_DIR", str(custom))
    assert bandit.BanditEffectsSeparator().weights.parent == custom


def test_sync_partial_failure_has_no_credit(server, tmp_path, monkeypatch):
    from clipflow.application.mcp import edit_workflow
    from clipflow.interfaces.mcp.compact_routes import CompactActions

    (tmp_path / "cut.mp4").touch()
    record = Mock()
    monkeypatch.setattr(edit_workflow, "record_samples", record)

    async def fail_audio(self, group, action, options):
        from mcp.types import ImageContent, TextContent

        if action == "frames":
            return [TextContent(type="text", text='{"frame_indices":[0]}'),
                    ImageContent(type="image", data="eA==", mimeType="image/jpeg")]
        raise ValueError("No audio")

    monkeypatch.setattr(CompactActions, "call", fail_audio)
    with pytest.raises(ToolError, match="No audio"):
        call(server, "review_edit", "sync", video="cut.mp4", start=0, end=1, run="a" * 32)
    record.assert_not_called()
