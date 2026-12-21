"""Check compact requests against the original operation and evidence contracts."""

import asyncio
import hashlib
import io
import json
import sys
import wave
from unittest.mock import Mock

import pytest

from clipflow.application.mcp.jobs import EditJobs
from clipflow.application.mcp.workspace import Workspace
from clipflow.interfaces.mcp.compact import create_compact_server
from clipflow.interfaces.mcp.compact_routes import CompactActions

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def call(server, name, **arguments):
    return asyncio.run(server.call_tool(name, arguments))


def test_guide_sets_are_deduplicated_and_preserve_structured_fields():
    server = create_compact_server(Mock())
    result = call(server, "project_context", guides=["@picture", "@audio", "mix_audio.render"])
    data = json.loads(result[0].text)
    assert "\n" not in result[0].text
    assert len(data["guides"]) == 9
    assert all("fields" in index for index in data["guides"].values())
    for name in ("mix_audio.render.AudioEvent", "export_edit.project.TimelineClip"):
        full = call(server, "project_context", guides=[name])
        assert json.loads(full[0].text)["guides"][name] == data["guides"][name]
    with pytest.raises(ToolError, match="16 distinct"):
        call(server, "project_context", guides=["@picture", "@audio", *[f"a.{i}" for i in range(8)]])


def test_scene_table_keeps_sparse_flags_nulls_and_thinning():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "done"}
    rows = [{"shot": "a", "speech": None, "no_sound": 0.9}, {"shot": "b", "speech": 0.0}]
    jobs.look_source.return_value = dict(shots=rows, thinned=True, skipped=[[1, 2]], sheets=[])
    server = create_compact_server(jobs)
    args = dict(video="v.mp4", start=0, end=4, table=True)
    jobs.look_source.return_value["sheets"] = [b"preview"]
    visual = call(server, "inspect_scene", **args)
    assert [item.type for item in visual] == ["text", "text", "image"]
    jobs.look_source.return_value["sheets"] = []
    reply = call(server, "inspect_scene", **args, include_frames=False)
    assert json.loads(visual[0].text) == json.loads(reply[0].text)
    data = json.loads(reply[0].text)
    assert data["shot_columns"] == ["shot", "speech", "extras"]
    assert data["shots"] == [["a", None, {"no_sound": 0.9}], ["b", 0.0, {}]]
    assert data["thinned"] and data["skipped"] == [[1, 2]]


def test_batch_shot_details_stay_ordered_across_missing_shot():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "done"}
    jobs.look_shot.side_effect = [dict(shot="a", sheets=[b"a"]), ValueError("missing"), dict(shot="b", sheets=[b"b"])]
    server = create_compact_server(jobs)
    for invalid in ([], ["a", "a"], [" "], list("abcde")):
        with pytest.raises(ToolError):
            call(server, "inspect_scene", video="v.mp4", shots=invalid)
    jobs.prepare_source.assert_not_called()
    parts = call(server, "inspect_scene", video="v.mp4", shots=["a", "x", "b"])
    jobs.prepare_source.assert_called_once_with("v.mp4")
    assert json.loads(parts[0].text)["shot"] == "a"
    assert json.loads(parts[3].text) == {"shot": "x", "error": "missing"}
    assert json.loads(parts[4].text)["shot"] == "b"
    assert [part.type for part in parts].count("image") == 2


def test_delivery_copies_mp4_without_overwriting_or_escaping(tmp_path):
    av = pytest.importorskip("av")
    server = create_compact_server(EditJobs(Workspace(tmp_path)))
    source = tmp_path / "output/mcp/test/composition.mp4"
    source.parent.mkdir(parents=True)
    with av.open(str(source), "w") as media:
        track = media.add_stream("libx264", rate=24)
        track.width, track.height = 64, 48
        media.mux(track.encode(av.VideoFrame(64, 48, "yuv420p")))
        media.mux(track.encode())
    options = {"video": str(source), "filename": "final.mp4"}
    result = json.loads(call(server, "export_edit", action="deliver", options=options)[0].text)
    assert result["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["output"] == "output/final.mp4"
    assert (tmp_path / result["output"]).read_bytes() == source.read_bytes()
    for name in ("final.mp4", "../bad.mp4", "NUL.mp4", "C:bad.mp4", "bad.mp4:data"):
        with pytest.raises(ToolError):
            call(server, "export_edit", action="deliver", options=dict(options, filename=name))
    with pytest.raises(ToolError):
        call(server, "export_edit", action="deliver", options={"video": result["output"], "filename": "new.mp4"})


def test_batch_fields_are_small_and_full_schema_is_unchanged():
    server = create_compact_server(Mock())
    names = ["export_edit.project", "mix_audio.render", "compose_layers.adjust", "explore_motion.render"]
    full = [call(server, "project_context", guide_for=g, action=a)[0].text
            for g, a in (name.split(".") for name in names)]
    body = call(server, "project_context", guides=[*names, "export_edit.project.ProjectPlan"])[0].text
    assert len(body) < sum(map(len, full)) / 10
    fields = json.loads(body)["guides"]
    for name, original in zip(names, full):
        schema = json.loads(original)["options"]
        assert set(fields[name]["fields"]) == set(schema["properties"])
        assert fields[name]["required"] == schema["required"]
    assert fields[names[0]]["defaults"]["reuse"] is True
    timing = call(server, "project_context", guides=["plan_cut.timing"])
    assert "cut_times" in json.loads(timing[0].text)["guides"]["plan_cut.timing"]["fields"]
    sdk = call(server, "project_context", guide_for="python")
    assert json.loads(sdk[0].text)["interpreter"] == sys.executable
    assert "edit" in fields["export_edit.project.ProjectPlan"]["required"]
    assert call(server, "project_context", guide_for="export_edit", action="project")[0].text == full[0]
    mixed = call(server, "project_context", guides=[*names, *names, "invalid", "export_edit.project.Clip"])
    batch = json.loads(mixed[0].text)["guides"]
    assert batch[names[0]] == fields[names[0]]
    assert "error" in batch["invalid"]
    assert "TimelineClip" in batch["export_edit.project.Clip"]["error"]
    for bad in (["missing"], ["export_edit.project.Unknown"], names * 5):
        with pytest.raises(ToolError):
            call(server, "project_context", guides=bad)


def test_source_wait_observes_one_failure_then_recovers(tmp_path, monkeypatch):
    from clipflow.application.sources import preparation

    jobs = EditJobs(Workspace(tmp_path))
    (tmp_path / "sample.mp4").touch()
    worker = Mock(side_effect=[ValueError("bad input"), {"shots": 2}])
    monkeypatch.setattr(preparation, "prepare_source", worker)
    assert jobs.prepare_source("sample.mp4", wait_seconds=5)["state"] == "failed"
    assert jobs.prepare_source("sample.mp4", wait_seconds=5) == {
        "state": "done", "shots": 2, "video": str(tmp_path / "sample.mp4")
    }
    assert worker.call_count == 2


def test_preview_wait_rechecks_same_request_only_on_completion():
    jobs = Mock()
    pending = dict(state="rendering", plans=["chapter"])
    jobs.apply_cut.side_effect = [pending, pending, dict(state="done", preview="result.mp4")]
    jobs.wait_for_cut.side_effect = [False, True]
    server = create_compact_server(jobs)
    for expected in ("rendering", "done"):
        reply = call(server, "preview_edit", plan="chapter", duck_db=-3, wait_seconds=10)
        assert json.loads(reply[0].text)["state"] == expected
    assert jobs.apply_cut.call_count == 3
    assert len(set(map(str, jobs.apply_cut.call_args_list))) == 1
    with pytest.raises(ToolError):
        call(server, "preview_edit", plan="chapter", wait_seconds=121)


def test_listen_batch_preserves_order_and_checks_bounds_before_sampling(monkeypatch):
    seen = []

    async def sample(self, group, action, args):
        seen.append((action, args["start"], args["end"]))
        return []

    monkeypatch.setattr(CompactActions, "call", sample)
    server = create_compact_server(Mock())
    args = {"path": "cut.mp4", "ranges": [[12, 22], [0, 5]]}
    call(server, "review_edit", action="listen", options=args)
    assert seen == [("listen", 12, 17), ("listen", 17, 22), ("listen", 0, 5)]
    for bad in ([[0, 5], [5, 21]], [[0, 1]] * 4, [[0]], []):
        with pytest.raises(ToolError):
            call(server, "review_edit", action="listen", options=dict(args, ranges=bad))
    assert len(seen) == 3


def test_project_summary_keeps_qa_and_full_report(monkeypatch):
    report = dict(output="output/run/preview.mp4", blocks=[{"cached": True}, {"cached": False}],
                  qa={"clock_ok": False}, compatibility=["Check timing"])

    async def render(self, group, action, options):
        return report

    monkeypatch.setattr(CompactActions, "call", render)
    server = create_compact_server(Mock())
    args = {"options": {"plan": "edit.json", "render": True}}
    result = json.loads(call(server, "export_edit", **args, summary=True)[0].text)
    assert result["report"] == "output/run/report.json"
    assert result["block_count"] == 2 and result["cached_blocks"] == 1
    assert "blocks" not in result and len(report["blocks"]) == 2
    assert result["qa"] == report["qa"] and result["compatibility"] == report["compatibility"]


def test_batch_error_never_credits_undelivered_audio(tmp_path, monkeypatch):
    from clipflow.application.editing import audio_review
    from clipflow.application.mcp import edit_workflow

    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", ""))
        stream.writeframes(bytes(48000))
    (tmp_path / "cut.mp4").write_bytes(b"test")
    server = create_compact_server(EditJobs(Workspace(tmp_path)))
    record = Mock()
    monkeypatch.setattr(edit_workflow, "record_samples", record)
    reader = Mock(side_effect=[wav.getvalue(), ValueError("missing audio"), wav.getvalue(), wav.getvalue()])
    monkeypatch.setattr(audio_review, "listen_audio", reader)
    options = {"path": "cut.mp4", "ranges": [[0, 1], [2, 3]], "run": "a" * 32}
    with pytest.raises(ToolError, match="missing audio"):
        call(server, "review_edit", action="listen", options=options)
    record.assert_not_called()
    parts = call(server, "review_edit", action="listen", options=options)
    assert sum(part.type == "audio" for part in parts) == 2
    assert [entry.args[-1] for entry in record.call_args_list] == [[0, 0.25], [2, 2.25]]


def test_clip_revision_revalidates_source_duration_and_preserves_original(tmp_path, monkeypatch):
    plan = {"edit": {
        "music_path": "song.wav", "music_start": 0, "music_end": 2,
        "clips": [{"asset_path": "scene.mp4", "source_start": 0, "source_end": 2,
                   "timeline_start": 0, "timeline_end": 2}],
    }}
    path = tmp_path / "project.json"
    path.write_text(json.dumps(plan))
    jobs = Mock(workspace=Workspace(tmp_path))
    server = create_compact_server(jobs)
    received = []

    async def render(self, group, action, options):
        received.append(options)
        return {"total": 48}

    monkeypatch.setattr(CompactActions, "call", render)
    update = {"index": 0, "speed": 0.5, "source_end": 1}
    for render_now in (False, True):
        args = {"plan": path.name, "clip_updates": [update], "render": render_now}
        call(server, "export_edit", options=args)
    assert received[0]["plan"] == received[1]["plan"]
    assert "clip_updates" not in received[0]
    clip = received[0]["plan"]["edit"]["clips"][0]
    assert (clip["speed"], clip["source_end"], clip["timeline_end"]) == (0.5, 1, 2)
    for bad in ([], [update, update], [dict(update, index=-1)], [dict(update, index=True)],
                [dict(update, timeline_end=1)], [{"index": 0, "speed": 0.5}]):
        with pytest.raises(ToolError):
            call(server, "export_edit", options={"plan": path.name, "clip_updates": bad})
    assert json.loads(path.read_text()) == plan
    assert len(received) == 2


def test_music_batch_checks_all_windows_and_preserves_song_seconds():
    jobs = Mock()
    jobs.look_song.side_effect = lambda audio, a, b: {"range": [a, b], "beats": [[a, 0.125]]}
    server = create_compact_server(jobs)
    for spans in ([], [[0, 3], [4, 35]], [[0, 1]] * 4, [[1]], [[2, 1]]):
        with pytest.raises(ToolError):
            call(server, "inspect_music", audio="music.wav", options={"ranges": spans})
    jobs.look_song.assert_not_called()
    spans = [[25, 45], [0, 30]]
    batch = call(server, "inspect_music", audio="music.wav", options={"ranges": spans})
    expected = [json.loads(call(server, "inspect_music", audio="music.wav", start=a, end=b)[0].text)
                for a, b in spans]
    assert json.loads(batch[0].text)["windows"] == expected


def test_effects_guide_matches_explicit_fields():
    server = create_compact_server(Mock())
    result = call(server, "project_context", guides=["@effects", "compose_layers.adjust.ScalarKey"])
    guides = json.loads(result[0].text)["guides"]
    assert len(guides) == 9
    assert all("fields" in item for item in guides.values())
    explicit = call(server, "project_context", guides=list(guides))
    assert json.loads(explicit[0].text)["guides"] == guides


def test_table_with_frames_waits_for_complete_preparation():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "preparing", "shots": 3}
    result = call(create_compact_server(jobs), "inspect_scene", video="clip.mp4", start=0, end=3,
                  table=True, include_frames=True, wait_seconds=1)
    assert json.loads(result[0].text)["state"] == "preparing"
    jobs.look_source.assert_not_called()


@pytest.mark.parametrize("name,action", [
    ("compose_layers", "color"), ("mix_audio", "render"), ("export_edit", "project"),
])
def test_plain_reports_preserve_all_fields_and_review_instructions(monkeypatch, name, action):
    report = {"timeline": [0.0, None, 1.123456789], "review_workflow": {"next": "Check: a, b"}}

    async def respond(self, group, action, options):
        return report

    monkeypatch.setattr(CompactActions, "call", respond)
    parts = call(create_compact_server(Mock()), name, action=action, options={})
    assert json.loads(parts[0].text) == report
    assert len(parts[0].text) < len(json.dumps(report, indent=2))


def test_already_wrapped_reports_keep_metadata_and_media():
    from mcp.types import TextContent

    from clipflow.interfaces.mcp.compact import _compact_report

    block = TextContent(type="text", text='{ "time": 1.5 }')
    assert _compact_report([block])[0].text == '{"time":1.5}'
    assert block.text == '{ "time": 1.5 }'
    assert _compact_report([block, block]) == [block, block]
    block.text = "{unfinished"
    assert _compact_report([block]) == [block]
