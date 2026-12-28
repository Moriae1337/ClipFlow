"""Check compact requests against the original operation and evidence contracts."""

import asyncio
import base64
import hashlib
import io
import json
import sys
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipflow.agent.jobs import EditJobs
from clipflow.agent.mcp.replies import compact_blocks, compact_report
from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.server import create_server
from clipflow.core.workspace import Workspace
from clipflow.editing.dialogue.voice_selection import LINE_FORMAT

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def call(server, name, **arguments):
    return asyncio.run(server.call_tool(name, arguments))


def test_guide_sets_are_deduplicated_and_preserve_structured_fields():
    server = create_server(Mock())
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
    server = create_server(jobs)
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


def test_batch_shot_details_share_one_sheet_across_missing_shot():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    strips = [cv2.imencode(".jpg", np.full((20, 80, 3), level, np.uint8))[1].tobytes() for level in (0, 255)]
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "done"}
    looks = dict(a=strips[:1], b=strips[1:])

    def look(video, shot, **_):
        if shot not in looks:
            raise ValueError("missing")
        return dict(shot=shot, sheets=looks[shot])

    jobs.look_shot.side_effect = look
    server = create_server(jobs)
    for invalid in ([], ["a", "a"], [" "], list("abcdefghijklmnopq")):
        with pytest.raises(ToolError):
            call(server, "inspect_scene", video="v.mp4", shots=invalid)
    jobs.prepare_source.assert_not_called()
    parts = call(server, "inspect_scene", video="v.mp4", shots=["a", "x", "b"])
    jobs.prepare_source.assert_called_once_with("v.mp4")
    assert json.loads(parts[0].text)["shot"] == "a"
    assert json.loads(parts[1].text) == {"shot": "x", "error": "missing"}
    assert json.loads(parts[2].text)["shot"] == "b"
    assert json.loads(parts[3].text) == {"rows": ["a", "b"]}
    assert [part.type for part in parts].count("image") == 1
    sheet = cv2.imdecode(np.frombuffer(base64.b64decode(parts[-1].data), np.uint8), cv2.IMREAD_COLOR)
    assert sheet.shape == (40, 80, 3) and sheet[5].max() < 20 and sheet[35].min() > 235
    assert [c.kwargs["size"] for c in jobs.look_shot.call_args_list] == ["strip"] * 3
    jobs.look_shot.side_effect = [dict(shot="a", sheets=[b"a"])]
    call(server, "inspect_scene", video="v.mp4", shot="a")
    assert jobs.look_shot.call_args.kwargs["size"] == "large"


def test_delivery_copies_mp4_without_overwriting_or_escaping(tmp_path):
    av = pytest.importorskip("av")
    server = create_server(EditJobs(Workspace(tmp_path)))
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
    assert result["output"] == "output/final/final.mp4"
    assert (tmp_path / result["output"]).read_bytes() == source.read_bytes()
    for name in ("final.mp4", "../bad.mp4", "NUL.mp4", "C:bad.mp4", "bad.mp4:data"):
        with pytest.raises(ToolError):
            call(server, "export_edit", action="deliver", options=dict(options, filename=name))
    with pytest.raises(ToolError):
        call(server, "export_edit", action="deliver", options={"video": result["output"], "filename": "new.mp4"})


def test_render_guide_from_wheel_record(tmp_path, monkeypatch):
    from importlib import metadata

    from clipflow.agent.mcp import guides

    monkeypatch.setattr("clipflow.setup.project_skills.SOURCE", tmp_path / "site")
    entry = metadata.PackagePath(str(Path("../../../share/clipflow/.agents/skills/clipflow-performance/SKILL.md")))
    entry.dist = Mock()
    doc = tmp_path / "references/effect-performance.md"
    doc.parent.mkdir()
    doc.write_text("Installed guide", encoding="utf8")
    entry.dist.locate_file.return_value = tmp_path / "SKILL.md"
    monkeypatch.setattr(metadata, "distribution", lambda name: Mock(files=[entry]))
    assert guides._render_docs("effect-performance")["markdown"] == "Installed guide"


def test_render_guides_come_from_the_host(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    skill = Path(".agents/skills/clipflow-performance")
    monkeypatch.chdir(tmp_path)
    (tmp_path / skill / "references").mkdir(parents=True)
    (tmp_path / skill / "references/python-rendering.md").write_text("Project text")
    server = create_server(Mock())
    index = json.loads(call(server, "project_context", guide_for="docs")[0].text)
    assert set(index["actions"]) == {"performance", "python-rendering", "effect-performance"}
    for topic in index["actions"]:
        reply = call(server, "project_context", guide_for="docs", action=topic)
        source = root / skill / ("SKILL.md" if topic == "performance" else f"references/{topic}.md")
        assert json.loads(reply[0].text)["markdown"] == source.read_text(encoding="utf8")
    with pytest.raises(ToolError, match="Unknown rendering guide"):
        call(server, "project_context", guide_for="docs", action="../README")


def test_batch_fields_are_small_and_full_schema_is_unchanged():
    server = create_server(Mock())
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
    timing = json.loads(timing[0].text)["guides"]["plan_cut.timing"]
    assert "cut_times" in timing["fields"]
    # An agent that sees only "a list of objects" has to guess the field names of a line.
    assert timing["formats"] == {"lines": LINE_FORMAT}
    assert '\\"at_music\\": song_seconds' in call(server, "project_context", guide_for="plan_cut")[0].text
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
    from clipflow.source import preparation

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
    server = create_server(jobs)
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

    monkeypatch.setattr(RoutedActions, "call", sample)
    server = create_server(Mock())
    args = {"path": "cut.mp4", "ranges": [[12, 22], [0, 5]]}
    call(server, "review_edit", action="listen", options=args)
    assert seen == [("listen", 12, 17), ("listen", 17, 22), ("listen", 0, 5)]
    for bad in ([[0, 5], [5, 21]], [[0, 1]] * 4, [[0]], []):
        with pytest.raises(ToolError):
            call(server, "review_edit", action="listen", options=dict(args, ranges=bad))
    assert len(seen) == 3


def test_project_summary_keeps_qa_and_full_report(monkeypatch):
    report = dict(output="output/run/preview.mp4", blocks=[{"cached": True}, {"cached": False}],
                  qa={"clock_ok": False}, compatibility=["Check timing"],
                  mix={"events": [{"event": i, "trimmed": i == 2, "source_short": i == 6} for i in range(9)],
                       "lufs": -16})

    async def render(self, group, action, options):
        return report

    monkeypatch.setattr(RoutedActions, "call", render)
    server = create_server(Mock())
    args = {"options": {"plan": "edit.json", "render": True}}
    result = json.loads(call(server, "export_edit", **args, summary=True)[0].text)
    assert result["report"] == "output/run/report.json"
    assert result["block_count"] == 2 and result["cached_blocks"] == 1
    assert "blocks" not in result and len(report["blocks"]) == 2
    events = report["mix"]["events"]
    assert result["mix"] == {"lufs": -16, "event_count": 9, "event_warnings": [events[2], events[6]]}
    full = json.loads(call(server, "export_edit", **args)[0].text)
    assert full["mix"] == report["mix"] and len(events) == 9
    assert result["qa"] == report["qa"] and result["compatibility"] == report["compatibility"]


def test_batch_error_never_credits_undelivered_audio(tmp_path, monkeypatch):
    from clipflow.agent import edit_workflow
    from clipflow.sound import sound_review as audio_review

    wav = io.BytesIO()
    with wave.open(wav, "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", ""))
        stream.writeframes(bytes(48000))
    (tmp_path / "cut.mp4").write_bytes(b"test")
    server = create_server(EditJobs(Workspace(tmp_path)))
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
    server = create_server(jobs)
    received = []

    async def render(self, group, action, options):
        received.append(options)
        return {"total": 48}

    monkeypatch.setattr(RoutedActions, "call", render)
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
    server = create_server(jobs)
    for spans in ([], [[0, 3], [4, 35]], [[0, 1]] * 4, [[1]], [[2, 1]]):
        with pytest.raises(ToolError):
            call(server, "inspect_music", audio="music.wav", options={"ranges": spans})
    jobs.look_song.assert_not_called()
    spans = [[25, 45], [0, 30]]
    batch = call(server, "inspect_music", audio="music.wav", options={"ranges": spans})
    expected = [json.loads(call(server, "inspect_music", audio="music.wav", start=a, end=b)[0].text)
                for a, b in spans]
    assert json.loads(batch[0].text)["windows"] == expected


def test_pictures_come_before_the_transcript_and_say_so():
    jobs = Mock()
    jobs.prepare_source.return_value = {"state": "preparing", "shots": 3}
    jobs.look_source.return_value = {"shots": [{"shot": "abc", "speech": None}], "sheets": [b"sheet"]}
    jobs.look_shot.side_effect = lambda *args, **kwargs: {"shot": "abc", "speech": None, "lines": [], "sheets": []}
    server = create_server(jobs)
    result = call(server, "inspect_scene", video="clip.mp4", start=0, end=3, table=True, wait_seconds=1)
    assert json.loads(result[0].text)["transcript"] == "preparing" and result[-1].mimeType == "image/jpeg"
    jobs.prepare_source.assert_called_with("clip.mp4", wait_seconds=1, until_shots=True)
    close = json.loads(call(server, "inspect_scene", video="clip.mp4", shot="abc")[0].text)
    assert close["lines"] is None and close["transcript"] == "preparing"
    jobs.prepare_source.return_value = {"state": "done"}
    close = json.loads(call(server, "inspect_scene", video="clip.mp4", shot="abc")[0].text)
    assert close["lines"] == [] and "transcript" not in close


def test_already_wrapped_reports_keep_metadata_and_media():
    from mcp.types import TextContent

    block = TextContent(type="text", text='{ "time": 1.5 }')
    assert compact_report([block])[0].text == '{"time":1.5}'
    assert block.text == '{ "time": 1.5 }'
    assert compact_report([block, block]) == [block, block]
    block.text = "{unfinished"
    assert compact_report([block]) == [block]


def test_several_sound_passages_separate_in_one_call(tmp_path, monkeypatch):
    from clipflow.sound import sound_timeline

    def separate(workspace, path, start, end, model):
        if start == 5:
            raise ValueError("No audio in the requested interval.")
        return dict(source=path, stem_origin=start, model=model)

    monkeypatch.setattr(sound_timeline, "separate_audio", separate)
    server = create_server(EditJobs(Workspace(tmp_path)))
    options = dict(path="v.mp4", ranges=[[1, 3], [5, 6], [8, 9.5]])
    takes = json.loads(call(server, "prepare_audio", action="separate", options=options)[0].text)["takes"]
    assert [take.get("stem_origin") for take in takes] == [1, None, 8]
    assert takes[0]["model"] == "bandit" and takes[1] == {
        "range": [5, 6], "error": "No audio in the requested interval."}
    for wrong in (dict(ranges=[]), dict(ranges=[[1, 2]] * 5), dict(ranges=[[1]]), dict(start=1), dict(ranges=[[5, 6]])):
        with pytest.raises(ToolError):
            call(server, "prepare_audio", action="separate", options=options | wrong)


def test_compact_motion_and_layer_guides_match_individual_requests():
    server = create_server(Mock())
    result = call(server, "project_context", guides=["@motion", "@layers"])
    guides = json.loads(result[0].text)["guides"]
    assert len(guides) == 9
    for name in ("explore_motion.render.TimelineClip", "compose_layers.add.LayerMask",
                 "compose_layers.adjust.EffectStack"):
        direct = call(server, "project_context", guides=[name])
        assert guides[name] == json.loads(direct[0].text)["guides"][name]


def test_compact_blocks_preserve_media_literals_and_structured_result():
    from mcp.types import ImageContent, TextContent

    image = ImageContent(type="image", data="YQ==", mimeType="image/jpeg")
    raw = '[\n  1.00000000000000001,\n  "a\u2028b\\nc"\n]'
    part = TextContent(type="text", text=raw)
    prose = TextContent(type="text", text="{\n  incomplete")
    data = {"ok": True}
    blocks = [image, part, prose]
    output, structured = compact_blocks((blocks, data))
    assert structured is data and output[0] is image and output[2] is prose
    assert output[1].text == '[1.00000000000000001,"a\u2028b\\nc"]'
    assert blocks[1].text == raw
    assert compact_blocks(output) is output


def test_invalid_action_options_point_to_an_executable_field_index():
    server = create_server(Mock())
    with pytest.raises(ToolError) as error:
        call(server, "compose_layers", action="add", options={"invalid_option": 1})
    assert "project_context(guides=['compose_layers.add'])" in str(error.value)
    guide = call(server, "project_context", guides=["compose_layers.add"])
    assert "path" in json.loads(guide[0].text)["guides"]["compose_layers.add"]["fields"]


def test_routed_guide_skips_unrelated_models_and_keeps_batch_options_isolated(monkeypatch):
    from clipflow.agent.mcp import guides

    server = create_server(Mock())
    monkeypatch.setattr(guides, "_own_models", Mock(side_effect=AssertionError))
    picture = call(server, "project_context", guides=["@picture"])
    assert "export_edit.project.EditPlan" in json.loads(picture[0].text)["guides"]
    first = guides._adjust_options({"properties": {}})
    second = guides._adjust_options({"properties": {}})
    assert first == second
    first["oneOf"][1]["properties"].clear()
    assert second["oneOf"][1]["properties"]
    assert guides._adjust_options({"properties": {}}) == second
