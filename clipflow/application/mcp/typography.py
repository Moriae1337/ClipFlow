"""Validate workspace inputs and publish a verified, synchronized typography layer."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.typography import TypographyPlan
from clipflow.rendering.fonts import installed_font_file
from clipflow.rendering.layer_compatibility import LayerMedia, check_layer, probe_layer_media
from clipflow.rendering.shared_fonts import PREFIX, shared_file
from clipflow.rendering.typography import analyze


def _font(workspace: Workspace, value: str) -> Path:
    if Path(value).suffix.lower() not in {".ttf", ".otf"}:
        raise ValueError("Expected an exact TTF or OTF filename")
    if value.startswith(PREFIX):
        return shared_file(value)
    local = workspace.contained(workspace.root / value)
    if local.is_file():
        return local
    if Path(value).name == value:
        found = installed_font_file(value)
        if found:
            return found
    raise ValueError(f"No such workspace or installed font: {value}")


def exact_rate(base: LayerMedia):
    """Reject clocks a constant-rate RGBA pipe would silently retime."""
    step, remainder = divmod(base.end, len(base.pts))
    if remainder or step <= 0 or any(t != i * step for i, t in enumerate(base.pts)):
        raise ValueError("Typography requires constant frame spacing and a zero start")
    return 1 / (base.tick * step)


def typography(workspace: Workspace, video: str, plan: TypographyPlan, export: bool) -> dict:
    """Inspect an editable plan or publish its JSON and a straight-alpha MOV."""
    source = workspace.video(video, allow_generated=True)
    base = probe_layer_media(source)
    rate = exact_rate(base)
    width, height = base.size
    fonts = {name: _font(workspace, name) for name in dict.fromkeys(t.font for t in plan.titles)}
    files = [fonts[title.font] for title in plan.titles]
    args = (plan, files, base.size, len(base.pts), rate)
    meta = dict(
        width=width,
        height=height,
        fps=str(rate),
        frames=len(base.pts),
        rendering="Rasterized QTRLE/ARGB, straight alpha. Native editor text is not exported.",
    )
    if not export:
        return {**meta, **analyze(*args)}

    with TemporaryDirectory() as tmp:
        mov = Path(tmp) / "titles.mov"
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "qtrle",
            "-pix_fmt",
            "argb",
            str(mov),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            report = analyze(*args, emit=proc.stdin.write)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg failed to encode the typography layer")
        checked = check_layer(base, probe_layer_media(mov))
        if not checked["compatible"]:
            raise ValueError(checked["problems"])
        directory = workspace.create_run("typography-" + uuid4().hex)
        target = directory / mov.name
        manifest = directory / "titles.json"
        data = dict(video=source.relative_to(workspace.root).as_posix(), plan=plan.model_dump(mode="json"))
        manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copyfile(mov, target)
    return {
        **meta,
        **report,
        "output": target.relative_to(workspace.root).as_posix(),
        "plan_path": manifest.relative_to(workspace.root).as_posix(),
        "alpha_mode": "straight",
        "codec": "qtrle",
    }
