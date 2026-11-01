"""Exercise the real CEP HTTP bridge with a simulated AE host callback."""

import json
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest


@pytest.fixture
def panel(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("CEP bridge integration requires Node.js")
    discovery = tmp_path / "bridge.json"
    calls = tmp_path / "calls.jsonl"
    bridge = Path(__file__).resolve().parents[1] / "extensions/clipflow-cep/js/mcp-bridge.js"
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
