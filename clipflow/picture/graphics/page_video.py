"""Turn a local web page that draws numbered frames on a canvas into a video."""

import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.tools import hyperframes_paths

TIMEOUT = 1800


def render_page(
    workspace: str | Path, page: str, output: str, *, width: int, height: int, fps: int | Fraction = 24,
    duration_frames: int = 1, stills: list[int] | tuple[int, ...] = (),
) -> dict:
    """Render trusted WebGL, Three.js or 2D canvas code with the Chrome that HyperFrames installed.

    The page has one `<canvas>` and defines `window.draw = frame => {...}`, which may be async. Frames
    count from 0. Only the page's own folder is served.

    Args:
        output: A new `.mov`, which keeps transparency, a new opaque `.mp4`, or a folder for `stills`.
        stills: Save only these frames as PNG files.

    Returns:
        The written paths and the graphics card that drew them.

    Raises:
        FileExistsError: The output already exists.
        RuntimeError: The page or the encoder failed.
    """
    ws = Workspace(Path(workspace))
    source, target = ws.contained(ws.root / page), ws.direct(ws.root / output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if any(type(n) is not int or n < 1 for n in (width, height, duration_frames)):
        raise ValueError("Expected a positive integer size and frame count")
    if type(fps) not in (int, Fraction) or not 1 <= fps <= 240:
        raise ValueError("Use an integer or Fraction frame rate from 1 to 240")
    if any(type(n) is not int or not 0 <= n < duration_frames for n in stills):
        raise ValueError("Choose stills from 0 to duration_frames - 1")
    if not stills and target.suffix.lower() not in (".mov", ".mp4"):
        raise ValueError("Use a .mov or .mp4 output")
    paths = [target / f"frame_{n:06d}.png" for n in stills] or [target]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    node, cli = hyperframes_paths()
    found = processes.run([str(node), str(cli), "browser", "path"], capture_output=True, text=True, encoding="utf-8")
    chrome = Path((found.stdout.strip().splitlines() or [""])[-1])
    if not chrome.is_file():
        raise FileNotFoundError("Chrome for rendering is missing. Run: hyperframes browser ensure")
    options = dict(
        folder=str(source.parent), page=source.name, chrome=str(chrome), modules=str(cli.parents[2]), width=width, height=height,
        frames=list(stills) or list(range(duration_frames)), files=[str(path) for path in paths] if stills else [], timeout=TIMEOUT,
    )
    command = [str(node), "--input-type=module", "-e", _RENDER, json.dumps(options)]
    (target if stills else target.parent).mkdir(parents=True, exist_ok=True)
    draft = target.with_name(f".{uuid4().hex}{target.suffix}")
    with tempfile.TemporaryFile() as log:
        try:
            if stills:
                status = processes.run(command, stdout=subprocess.DEVNULL, stderr=log).returncode
            else:
                # Chrome's PNG frames go into the MOV as they are, so nothing is lost or encoded twice.
                codec = ["-c:v", "copy"] if target.suffix.lower() == ".mov" else [
                    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "16",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
                with processes.popen(command, stdout=subprocess.PIPE, stderr=log) as drawing:
                    encoded = processes.run(["ffmpeg", "-v", "error", "-f", "image2pipe", "-c:v", "png", "-framerate", str(fps),
                                             "-i", "-", *codec, str(draft)], stdin=drawing.stdout, capture_output=True, text=True)
                    assert drawing.stdout is not None
                    drawing.stdout.close()  # A failed encoder must not leave the page waiting to write.
                status = drawing.returncode
                if not status and encoded.returncode:
                    raise RuntimeError("Encoding failed: " + encoded.stderr[-1500:])
            log.seek(0)
            report = log.read().decode("utf-8", errors="replace").strip()
            if status:
                raise RuntimeError("The page failed: " + report[-1500:])
            if not stills:
                draft.rename(target)
        finally:
            draft.unlink(missing_ok=True)
    return dict(files=[path.relative_to(ws.root).as_posix() for path in paths], gpu=report.splitlines()[-1] if report else "")


_RENDER = r"""
import fs from "node:fs"; import http from "node:http"; import path from "node:path"; import {createRequire} from "node:module";
const o = JSON.parse(process.argv[1]), root = path.resolve(o.folder), errors = [];
const types = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".css": "text/css"};
const server = http.createServer((request, reply) => {
  const file = path.resolve(root, "." + decodeURIComponent(new URL(request.url, "http://localhost").pathname));
  if (!file.startsWith(root + path.sep) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    if (!file.endsWith("favicon.ico")) errors.push("Missing file: " + path.relative(root, file));
    return reply.writeHead(404).end();
  }
  reply.writeHead(200, {"content-type": types[path.extname(file)] ?? "application/octet-stream"}); fs.createReadStream(file).pipe(reply);
});
await new Promise(done => server.listen(0, "127.0.0.1", done));
const puppeteer = createRequire(path.join(o.modules, "x.js"))("puppeteer-core");
const args = ["--ignore-gpu-blocklist", "--force_high_performance_gpu", ...(process.platform === "win32" ? ["--use-angle=d3d11"] : [])];
const browser = await puppeteer.launch({executablePath: o.chrome, headless: "shell", args, protocolTimeout: o.timeout * 1000,
  defaultViewport: {width: o.width, height: o.height}});
const stop = async (status, text) => { process.stderr.write(text + "\n"); await browser.close(); process.exit(status); };
setTimeout(() => stop(1, `No result after ${o.timeout} seconds`), o.timeout * 1000);
try {
  const page = await browser.newPage();
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", line => { if (line.type() === "error" && !line.text().includes("404")) errors.push(line.text()); });
  await page.goto(`http://127.0.0.1:${server.address().port}/${encodeURIComponent(o.page)}`);
  for (let wait = 0; !await page.evaluate(() => typeof window.draw === "function"); wait++) {
    if (errors.length || wait > 300) throw Error("The page did not define window.draw");
    await new Promise(done => setTimeout(done, 100));
  }
  const size = await page.evaluate(() => { const c = document.querySelector("canvas"); return c && [c.width, c.height]; });
  if (String(size) !== `${o.width},${o.height}`) throw Error(`Expected a ${o.width}x${o.height} canvas, got ${size && size.join("x")}`);
  for (const [index, frame] of o.frames.entries()) {
    const data = await page.evaluate(async frame => { await window.draw(frame); return document.querySelector("canvas").toDataURL("image/png"); }, frame);
    if (errors.length) throw Error("Drawing failed");
    const png = Buffer.from(data.slice(22), "base64");
    if (o.files.length) fs.writeFileSync(o.files[index], png, {flag: "wx"});
    else if (!process.stdout.write(png)) await new Promise(done => process.stdout.once("drain", done));
  }
  const gpu = await page.evaluate(() => { const gl = document.createElement("canvas").getContext("webgl2"), info = gl?.getExtension("WEBGL_debug_renderer_info");
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "no WebGL"; });
  if (!o.files.length) await new Promise(done => process.stdout.end(done));
  await stop(0, gpu);
} catch (error) { await stop(1, [...errors, error.message].join("\n")); }
"""
