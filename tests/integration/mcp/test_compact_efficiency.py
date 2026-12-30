"""Check compact requests against the original operation and evidence contracts."""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipflow.agent.mcp.replies import compact_blocks
from clipflow.agent.mcp.server import create_server

pytest.importorskip("mcp")
from mcp.server.fastmcp.exceptions import ToolError


def call(server, name, **arguments):
    return asyncio.run(server.call_tool(name, arguments))


def test_skill_from_wheel_record(tmp_path, monkeypatch):
    from importlib import metadata

    from clipflow.setup.project_skills import PERFORMANCE, bundled_file

    monkeypatch.setattr("clipflow.setup.project_skills.SOURCE", tmp_path / "site")
    entry = metadata.PackagePath(str(Path("../../../share/clipflow/.agents/skills/clipflow-performance/SKILL.md")))
    entry.dist = Mock()
    entry.dist.locate_file.return_value = tmp_path / "SKILL.md"
    monkeypatch.setattr(metadata, "distribution", lambda name: Mock(files=[entry]))
    assert bundled_file(PERFORMANCE) == tmp_path / "SKILL.md"


def test_several_sound_passages_separate_in_one_call(server, monkeypatch):
    from clipflow.sound import sound_timeline

    def separate(workspace, path, start, end, model):
        if start == 5:
            raise ValueError("No audio in the requested interval.")
        return dict(source=path, stem_origin=start, model=model)

    monkeypatch.setattr(sound_timeline, "separate_audio", separate)
    options = dict(path="v.mp4", ranges=[[1, 3], [5, 6], [8, 9.5]])
    takes = json.loads(call(server, "prepare_audio", action="separate", options=options)[0].text)["takes"]
    assert [take.get("stem_origin") for take in takes] == [1, None, 8]
    assert takes[0]["model"] == "bandit" and takes[1] == {
        "range": [5, 6], "error": "No audio in the requested interval."}
    for wrong in (dict(ranges=[]), dict(ranges=[[1, 2]] * 5), dict(ranges=[[1]]), dict(start=1), dict(ranges=[[5, 6]])):
        with pytest.raises(ToolError):
            call(server, "prepare_audio", action="separate", options=options | wrong)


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


def test_invalid_action_options_name_missing_and_unknown_fields():
    server = create_server(Mock())
    with pytest.raises(ToolError) as error:
        call(server, "edit_visuals", action="segment", options={"invalid_option": 1})
    assert "video" in str(error.value) and "invalid_option" in str(error.value)
