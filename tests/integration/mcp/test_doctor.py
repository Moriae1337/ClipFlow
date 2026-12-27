"""Check the boundary between a local server and client permissions."""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

from clipflow import sdk
from clipflow.cli import main


def test_required_weights_and_paired_media(monkeypatch, tmp_path, capsys):
    session = AsyncMock()
    names = ["project_context", "inspect_scene", "review_edit", "export_edit"]
    session.list_tools.return_value = SimpleNamespace(tools=[SimpleNamespace(name=name) for name in names])

    @asynccontextmanager
    async def connect(workspace):
        assert workspace == tmp_path
        yield session

    monkeypatch.setattr(sdk, "editing_session", connect)
    info = dict(executables={"ffmpeg": True}, writable=True, models={"sam": {"status": "present"}})
    context = SimpleNamespace(isError=False, content=[SimpleNamespace(text=json.dumps(info))])
    media = SimpleNamespace(isError=False, content=[SimpleNamespace(type="image", data="pixels")])
    session.call_tool.side_effect = [context, context, media, context, media]
    command = ["doctor", "--workspace", str(tmp_path)]
    assert main([*command, "--require-model", "clap"]) == 1
    missing = json.loads(capsys.readouterr().out)
    assert missing["missing_models"] == ["clap"] and not missing["ok"]
    assert main([*command, "--full", "--video", "sample.mp4"]) == 1
    assert not json.loads(capsys.readouterr().out)["media"]
    media.content.append(SimpleNamespace(type="audio", data="samples"))
    assert main([*command, "--require-model", "sam", "--video", "sample.mp4"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and result["host_approval"] == "untested"
