"""Check local font discovery and visual samples through MCP."""

import base64
import io
import json
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from clipflow.rendering import fonts
from clipflow.rendering.font_diagnostics import font_diagnostics


def test_shared_font_reference_and_ass_name(tmp_path, monkeypatch):
    from clipflow.application.mcp.typography import _font
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.rendering.shared_fonts import ass_fonts

    data = tmp_path / "shared [data], test"
    folder = data / "fonts"
    folder.mkdir(parents=True)
    path = folder / "Caption.otf"
    path.touch()
    project = tmp_path / "project"
    project.mkdir()
    ws = Workspace(project)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(data))
    monkeypatch.setattr(fonts, "_font_dirs", lambda: [])
    monkeypatch.setattr(fonts.ImageFont, "FreeTypeFont", lambda *a: SimpleNamespace(getname=lambda: ("Test", "Bold")))
    result = fonts.list_fonts("test bold")
    ref = result["shared_files"]["Test Bold"][0]
    assert ref == "shared:fonts/Caption.otf"
    assert _font(ws, ref) == path
    assert ass_fonts().startswith(":fontsdir=")
    with pytest.raises(ValueError):
        _font(ws, "shared:fonts/../Caption.otf")
    (folder / "notes.txt").touch()
    with pytest.raises(ValueError, match="TTF or OTF"):
        ass_fonts()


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
    with pytest.raises(ValueError, match="printable"):
        fonts.measure_text(text, "Example", 64)


@pytest.mark.parametrize("names", [[], ["X"] * 9])
def test_bound_sheet_size(names):
    with pytest.raises(ValueError, match="1 to 8"):
        fonts.preview_fonts("Title", names)


def test_reject_unknown_before_any_render(monkeypatch):
    monkeypatch.setattr(fonts, "_installed_names", lambda: {"example": "Example"})
    monkeypatch.setattr(fonts, "_sample", lambda *args: pytest.fail("unexpected render"))
    with pytest.raises(ValueError, match="list_fonts"):
        fonts.preview_fonts("Title", ["example", "../outside.ttf"])
    with pytest.raises(ValueError, match="list_fonts"):
        fonts.measure_text("Title", "../outside.ttf", 64)


@pytest.mark.parametrize("size,spacing,outline", [
    (0, 0, 0), (513, 0, 0), (float("nan"), 0, 0), (60, float("inf"), 0),
    (60, -129, 0), (60, 0, -1), (60, 0, 65), (60, 0, float("nan")),
])
def test_measure_rejects_invalid_dimensions(size, spacing, outline):
    with pytest.raises(ValueError, match="font_size"):
        fonts.measure_text("Title", "Example", size, spacing, outline)


def test_measure_rejects_oversized_canvas_before_render(monkeypatch):
    monkeypatch.setattr(fonts, "_installed_names", lambda: {"example": "Example"})
    monkeypatch.setattr(fonts, "_render_title", lambda *a, **kw: pytest.fail("unexpected render"))
    with pytest.raises(ValueError, match="canvas"):
        fonts.measure_text("W" * 64, "Example", 512)


@pytest.mark.parametrize("spacing,outline", [(2.5, 4), (-1, 0)])
def test_measure_matches_independent_positioned_ass_frame(tmp_path, monkeypatch, spacing, outline):
    monkeypatch.setattr(fonts, "_installed_names", lambda: {"arial": "Arial"})
    result = fonts.measure_text("Gojo / ҐЇ", "arial", 76, spacing, outline)
    # Use override tags and a different canvas and position from the measuring mask.
    script = r"""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,{\an5\pos(473,329)\fnArial\fs76\fspSPACE\bordBORDER\shad0\1c&HFFFFFF&\3c&HFFFFFF&}Gojo / ҐЇ
"""
    (tmp_path / "actual.ass").write_text(
        script.replace("SPACE", str(spacing)).replace("BORDER", str(outline)), encoding="utf-8",
    )
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=1280x720",
        "-vf", "ass=actual.ass", "-frames:v", "1", "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], cwd=tmp_path)
    frame = Image.frombytes("L", (1280, 720), raw)
    b = result["bounds"]
    assert result["alignment"] == 5
    assert frame.getbbox() == (473 + b["left"], 329 + b["top"], 473 + b["right"], 329 + b["bottom"])
    assert result["width"] == b["right"] - b["left"]
    assert result["height"] == b["bottom"] - b["top"]
    assert result["font_diagnostics"]["selections"][0]["font"] == "Arial"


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


def test_diagnostics_group_interleaved_styles_and_deduplicate_glyph_errors():
    log = [
        "fontselect: (Anton, 400, 0) -> Anton-Regular, 0, Anton-Regular",
        "fontselect: (Montserrat Bold, 400, 0) -> C:\\Fonts\\arial.ttf, 0, ArialMT",
        "fontselect: (Anton, 700, 100) -> /fonts/anton.otf, 0, Anton-BoldItalic",
        "Glyph 0x407 not found, selecting one more font for (Anton, 400, 0)",
        "fontselect: (Anton, 400, 0) -> ArialMT, 0, ArialMT",
        "fontselect: failed to find any fallback with glyph 0x10FFFD for font: (Anton, 700, 100)",
        "fontselect: (Montserrat ExtraBold, 400, 0) -> /fonts/font.otf, 0, Montserrat-ExtraBold",
    ]
    report = font_diagnostics(f"[Parsed_ass_1 @ 0xff] {line}\r\n" for line in log * 3)
    assert not report["truncated"]
    regular, mismatch, italic, matched = report["selections"]
    assert regular == {
        "font": "Anton", "weight": 400, "slant": 0, "selected_faces": ["Anton-Regular", "ArialMT"],
        "fallback_codepoints": ["U+0407"], "missing_codepoints": [], "warnings": ["glyph_fallback_requested"],
    }
    assert mismatch["selected_faces"] == ["ArialMT"]
    assert mismatch["warnings"] == ["possible_font_substitution"]
    assert italic["missing_codepoints"] == ["U+10FFFD"]
    assert italic["warnings"] == ["missing_glyph"]
    assert matched["warnings"] == []
    assert "Fonts" not in str(report) and "/fonts" not in str(report)


def test_diagnostics_bound_reports_and_ignore_unrelated_messages():
    assert font_diagnostics(["title: fontselect: (A, 400, 0) -> X, 0, X", "no text"]) == {
        "selections": [], "truncated": False,
    }
    report = font_diagnostics(f"Glyph 0x{i:X} not found, selecting one more font for (A, 400, 0)" for i in range(90))
    assert report["truncated"] and len(report["selections"][0]["fallback_codepoints"]) == 32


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
            args = {"text": "Title", "font": "Arial", "font_size": 80, "spacing": 2}
            plain = await server.call_tool("measure_text", args)
            outlined = await server.call_tool("measure_text", {**args, "outline": 5})
            for axis in ("width", "height"):
                assert json.loads(outlined[0].text)[axis] > json.loads(plain[0].text)[axis] > 0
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
