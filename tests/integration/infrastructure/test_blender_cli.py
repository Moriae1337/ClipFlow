"""Check the approval boundary without executing workspace Python."""

import json
import sys
from fractions import Fraction

import pytest

from clipflow.interfaces.cli import main
from clipflow.interfaces.commands import blender


@pytest.fixture
def review(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_BLENDER_EXE", sys.executable)
    scene = tmp_path / "orbit"
    scene.mkdir()
    (scene / "scene.py").write_bytes(b"original")
    (scene / "sky.jpg").write_bytes(b"stars")
    calls = []

    def execute(ws, executable, request, **options):
        calls.append((request, options))
        return {"status": "preview" if "frames" in request else "rendered"}

    monkeypatch.setattr(blender, "run_blender_revision", execute)

    def invoke(action="preview", approval=None, **changes):
        data = dict(scene="orbit", width=640, height=360, duration_frames=120, assets=["sky.jpg"])
        if action == "render":
            data.update(source_id="orbit", fps_num=30000, fps_den=1001)
        data.update(changes)
        (tmp_path / "request.json").write_text(json.dumps(data), encoding="utf-8")
        args = ["blender", action, "--request", "request.json"]
        if approval is not None:
            args.extend(["--approve-sha256", approval])
        code = main(args)
        return code, json.loads(capsys.readouterr().out)

    return invoke, scene, calls


@pytest.mark.parametrize("action", ["preview", "render"])
def test_only_reviewed_request_runs(review, action):
    invoke, _, calls = review
    code, report = invoke(action)
    assert code == 2 and report["reason"] == "missing_approval" and not calls
    digest = report["sha256"]
    assert len(digest) == 64
    code, result = invoke(action, digest)
    assert code == 0 and result["status"] == ("preview" if action == "preview" else "rendered")
    (request, options), = calls
    assert options == {"approved_fingerprint": digest, "trusted": True}
    if action == "render":
        assert request["fps"] == Fraction(30000, 1001)
    else:
        assert request["frames"] == (1, 60, 120)


@pytest.mark.parametrize("file", ["scene.py", "sky.jpg"])
def test_changed_inputs_require_new_approval(review, file):
    invoke, scene, calls = review
    digest = invoke()[1]["sha256"]
    for changes in (dict(frames=[1]), dict(parameters={"zoom": 2}), dict(action="render")):
        assert invoke(approval=digest, **changes)[1]["reason"] == "digest_mismatch"
    (scene / file).write_bytes(b"changed")
    code, report = invoke(approval=digest)
    assert code == 2 and report["reason"] == "digest_mismatch" and not calls


def test_invalid_input_never_executes(review):
    invoke, _, calls = review
    for changes in (dict(frames=[0]), dict(action="render", fps_den=0), dict(scene="../orbit"),
                    dict(trusted=True), dict(width=True), dict(assets=["missing.jpg"])):
        code, report = invoke(**changes)
        assert code == 1 and report["status"] == "error"
    assert not calls
