"""Check local font discovery and visual samples through MCP."""

import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from clipflow.rendering import fonts


def test_list_fonts_reads_collections_deduplicates_and_pages(tmp_path, monkeypatch):
    for file in ["titles.TTC", "regular.otf", "broken.ttf", "skip.txt"]:
        (tmp_path / file).touch()

    def face(path, size, index):
        assert not path.endswith(".txt")
        if path.endswith("broken.ttf") or index > 1:
            raise OSError
        return SimpleNamespace(getname=lambda: ("Example", ("Regular", "Bold")[index]))

    monkeypatch.setattr(fonts, "_font_dirs", lambda: [tmp_path])
    monkeypatch.setattr(fonts.ImageFont, "FreeTypeFont", face)
    assert fonts.list_fonts("EXAM", limit=1) == {"fonts": ["Example"], "total": 2, "next_offset": 1}
    assert fonts.list_fonts(offset=1) == {"fonts": ["Example Bold"], "total": 2, "next_offset": None}
    assert fonts.list_fonts("absent") == {"fonts": [], "total": 0, "next_offset": None}


@pytest.mark.parametrize("offset,limit", [(-1, 20), (0, 0), (0, 101)])
def test_bad_page(offset, limit):
    with pytest.raises(ValueError, match="offset"):
        fonts.list_fonts(offset=offset, limit=limit)


@pytest.mark.parametrize("text", [" ", "A\nB", "X" * 65, r"{\b1}GOJO", r"GO\NJO", "\0"])
def test_plain_text_only(text):
    with pytest.raises(ValueError, match="printable"):
        fonts.preview_fonts(text, ["Example"])


@pytest.mark.parametrize("names", [[], ["X"] * 9])
def test_bound_sheet_size(names):
    with pytest.raises(ValueError, match="1 to 8"):
        fonts.preview_fonts("Title", names)


def test_reject_unknown_before_any_render(monkeypatch):
    monkeypatch.setattr(fonts, "_installed_names", lambda: {"example": "Example"})
    monkeypatch.setattr(fonts, "_sample", lambda *args: pytest.fail("unexpected render"))
    with pytest.raises(ValueError, match="list_fonts"):
        fonts.preview_fonts("Title", ["example", "../outside.ttf"])


def test_report_actual_faces_without_local_paths():
    log = (
        "fontselect: (Example, 400, 0) -> /fonts/other.ttf, 0, Other-Regular\r\n"
        "Glyph 0x407 not found, selecting one more font for (Example, 400, 0)\n"
        "fontselect: (Example, 400, 0) -> ArialMT, 0, ArialMT\n"
    )
    assert fonts._selection(log) == {
        "selected_faces": ["Other-Regular", "ArialMT"], "glyph_fallback_reported": True,
    }
    assert fonts._selection("") == {"selected_faces": [], "glyph_fallback_reported": False}


def test_mcp_compares_plain_text_without_workspace_artifacts(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server

    # The backend can resolve a different face on each host. Only the request is fixed.
    monkeypatch.setattr(fonts, "_installed_names", lambda: {"arial": "Arial", "impact": "Impact"})

    async def check():
        jobs = EditJobs(Workspace(tmp_path))
        try:
            server = create_server(jobs)
            page = await server.call_tool("list_fonts", {"query": "ria"})
            assert json.loads(page[0].text)["fonts"] == ["Arial"]
            result = await server.call_tool("preview_fonts", {"text": "GOJO / ҐЇ", "fonts": ["impact", "Arial"]})
            metadata = json.loads(result[0].text)
            assert metadata["text"] == "GOJO / ҐЇ"
            assert [row["font"] for row in metadata["samples"]] == ["Impact", "Arial"]
            assert result[2].mimeType == "image/jpeg"
            sheet = Image.open(io.BytesIO(base64.b64decode(result[2].data)))
            for y in (0, sheet.height // 2):
                title = sheet.crop((0, y + 40, sheet.width, y + sheet.height // 2))
                assert title.convert("L").getextrema()[1] > 180
        finally:
            jobs.close()

    anyio.run(check)
    assert not list(tmp_path.iterdir())
