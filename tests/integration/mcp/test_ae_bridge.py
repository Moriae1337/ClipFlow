"""Exercise the real CEP HTTP bridge with a simulated AE host callback."""

import json
import shutil
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tests.helpers.paths import PROJECT_ROOT


@pytest.fixture
def panel(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("CEP bridge integration requires Node.js")
    discovery = tmp_path / "bridge.json"
    calls = tmp_path / "calls.jsonl"
    bridge = PROJECT_ROOT / "extensions/clipflow-cep/js/mcp-bridge.js"
    script = r"""
const fs = require('fs');
const vm = require('vm'), path = require('path');
const bridge = require(process.argv[1]);
const elements = {};
const element = () => ({options:[], addEventListener:()=>{}, appendChild:function(e){this.options.push(e);}});
const panelWindow = {ClipFlowMCPBridge:{start:options => {
  options.discoveryPath = process.argv[2];
  return bridge.start(options);
}}, cep:{evalScript:(script, callback) => {
  const host = {
    listProjectMedia:() => JSON.stringify({success:true,videos:[],audios:[]}),
    importPlan:raw => {
      const plan = JSON.parse(raw);
      fs.appendFileSync(process.argv[3], JSON.stringify(plan) + '\n');
      return plan.includes('empty') ? '' : JSON.stringify(plan.includes('fail') ?
        {success:false,error:'AE rejected plan'} :
        {success:true,composition:'ClipFlow test',message:'Created composition'});
    }
  };
  const result = vm.runInNewContext(script, {ClipFlowHost:host});
  setTimeout(() => callback(result), 150);
}}};
vm.runInNewContext(fs.readFileSync(path.join(path.dirname(process.argv[1]), 'panel.js'), 'utf8'), {
  window:panelWindow, document:{getElementById:id => elements[id] || (elements[id] = element()), createElement:element}
});
"""
    process = subprocess.Popen([node, "-e", script, str(bridge), str(discovery), str(calls)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while not discovery.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert discovery.exists(), process.communicate(timeout=2)[1].decode()
        yield discovery, calls
    finally:
        process.terminate()
        process.communicate(timeout=5)


@pytest.mark.parametrize("count", [1, 2])
def test_import_agent_cut_to_ae(panel, tmp_path, monkeypatch, count):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.editing import agent_cut
    from clipflow.application.mcp.ae_bridge import AfterEffectsBridge
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    video, music = tmp_path / "v.mp4", tmp_path / "s.wav"
    video.touch()
    music.touch()
    plans = []
    for index in range(count):
        item = tmp_path / f"{index}.edit_plan.json"
        item.write_text("{}")
        plans.append(str(item))
    inputs = dict(plan=plans[0]) if count == 1 else dict(plans=plans)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    jobs._ae_bridge = AfterEffectsBridge(panel[0])
    monkeypatch.setattr(agent_cut, "unresolved", lambda *_: [])

    def render(path, *, output_dir, **kwargs):
        final = output_dir / "cut.final.edit_plan.json"
        preview = output_dir / "cut.final.mp4"
        preview.touch()
        clips = [dict(asset_path=str(video), source_start=i, source_end=i + 1,
                      timeline_start=i, timeline_end=i + 1) for i in range(count)]
        final.write_text(json.dumps(dict(music_path=str(music), music_end=count, clips=clips)))
        return dict(plan=str(final), preview=str(preview), source_effects=bool(count == 2))

    monkeypatch.setattr(agent_cut, "apply_cut", render)

    async def check():
        server = create_server(jobs)
        for _ in range(200):
            done = jobs.apply_cut(**inputs)
            if done["state"] != "rendering":
                break
            await anyio.sleep(0.02)
        assert done["state"] == "done" and done["look_final_args"] == inputs
        args = dict(final_plan=done["plan"], **done["look_final_args"])
        jobs.look_final(**inputs, answer=dict(speech=["none"] * count, redo=False))

        async def send():
            result = await server.call_tool("import_cut_to_ae", args)
            return json.loads((result[0] if isinstance(result, tuple) else result)[0].text)

        with pytest.raises(ValueError, match="differs"):
            jobs.import_cut_to_ae(plans[0], **inputs)
        if count == 2:
            assert (await send())["state"] == "needs_review"
            args["allow_audio_differences"] = True
        assert not panel[1].exists()
        pending = await send()
        assert pending["state"] == "pending"
        await anyio.sleep(0.3)
        receipt = await send()
        assert receipt["state"] == "completed" and receipt["request_id"] == pending["request_id"]
        assert [json.loads(line) for line in panel[1].read_text(encoding="utf8").splitlines()] == [done["plan"]]
        Path(plans[0]).write_text('{"changed":true}')
        with pytest.raises(ValueError, match="has not finished"):
            jobs.import_cut_to_ae(**args)

    try:
        anyio.run(check)
    finally:
        jobs.close()


def test_ae_cut_import_checks_media_timing_and_ducking(tmp_path):
    from clipflow.application.mcp.ae_bridge import check_cut_import
    from clipflow.application.mcp.workspace import Workspace

    workspace = Workspace(tmp_path)
    final = tmp_path / "final.edit_plan.json"
    video, audio = tmp_path / "v.mp4", tmp_path / "s.wav"
    video.touch()
    audio.touch()
    clip = dict(asset_path=str(video), source_start=0, source_end=1, timeline_start=0, timeline_end=1)
    voice = dict(asset_path=str(audio), source_start=0, source_end=1, timeline_start=0, music_duck=0.7)
    edit = dict(music_path=str(audio), music_end=1, clips=[clip], dialogue_overlays=[voice])
    final.write_text(json.dumps(edit))
    assert "duck" in check_cut_import(workspace, final, False)[0]
    clip.update(speed=2, source_end=2)
    final.write_text(json.dumps(edit))
    with pytest.raises(ValueError, match="speed"):
        check_cut_import(workspace, final, False)
    clip.update(speed=1, source_end=1, asset_path=str(tmp_path.parent / "outside.mp4"))
    final.write_text(json.dumps(edit))
    with pytest.raises(ValueError, match="workspace"):
        check_cut_import(workspace, final, False)


def test_import_acknowledgement_deduplicates_and_reports_host_errors(panel, tmp_path):
    from clipflow.application.mcp.ae_bridge import AfterEffectsBridge

    discovery, calls = panel
    client = AfterEffectsBridge(discovery)
    plan = tmp_path / "quoted ' монтаж.edit_plan.json"
    plan.write_text("{}", encoding="utf-8")
    assert client.import_plan(plan, "edit1")["state"] == "pending"
    assert client.import_plan(plan, "edit1")["state"] == "pending"
    with pytest.raises(RuntimeError, match="busy"):
        client.import_plan(plan, "edit2")
    time.sleep(0.25)
    result = client.import_plan(plan, "edit1")
    assert result["state"] == "completed"
    assert result["composition"] == "ClipFlow test"
    assert calls.read_text(encoding="utf-8").splitlines() == [json.dumps(str(plan), ensure_ascii=False, separators=(",", ":"))]
    failed = tmp_path / "fail.edit_plan.json"
    failed.write_text("{}")
    client.import_plan(failed, "edit3")
    time.sleep(0.25)
    assert client.import_plan(failed, "edit3") == {"request_id": "edit3", "state": "failed", "error": "AE rejected plan"}
    with pytest.raises(RuntimeError, match="different plan"):
        client.import_plan(failed, "edit1")
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    client.import_plan(empty, "edit4")
    time.sleep(0.25)
    result = client.import_plan(empty, "edit4")
    assert result["state"] == "failed"
    assert "did not confirm" in result["error"]


def test_bridge_rejects_unauthenticated_requests_and_changed_session(panel, tmp_path):
    from clipflow.application.mcp.ae_bridge import AfterEffectsBridge

    discovery, calls = panel
    endpoint = json.loads(discovery.read_text())
    request = Request("http://127.0.0.1:%s/imports" % endpoint["port"], data=b"{}", method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request, timeout=2)
    assert error.value.code == 403
    assert not calls.exists()
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    client = AfterEffectsBridge(discovery)
    client.import_plan(plan, "edit1")
    with pytest.raises(RuntimeError, match="busy"):
        client.import_plan(plan, "edit2")
    endpoint["token"] = "a different panel session"
    discovery.write_text(json.dumps(endpoint))
    with pytest.raises(RuntimeError, match="session changed"):
        client.import_plan(plan, "edit1")
    with pytest.raises(RuntimeError, match="Unauthorized"):
        client.import_plan(plan, "edit2")


def test_closed_panel_has_actionable_error(tmp_path):
    from clipflow.application.mcp.ae_bridge import AfterEffectsBridge

    with pytest.raises(RuntimeError, match="Open.*ClipFlow"):
        AfterEffectsBridge(tmp_path / "absent.json").import_plan(tmp_path / "plan.json", "edit1")
