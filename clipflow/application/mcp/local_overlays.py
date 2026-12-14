"""Search local paths and inspect selected visual assets on demand."""

import json
import os
import re
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageChops, ImageDraw

from clipflow.application.mcp.workspace import VIDEO_SUFFIXES, Workspace
from clipflow.infrastructure.json_io import digest_json, write_json_atomic


class LocalOverlays:
    """Search visual assets inside the workspace."""

    suffixes = VIDEO_SUFFIXES | {".png", ".ass"}

    def __init__(self, workspace: Workspace, folders: list[str]):
        self.workspace = workspace
        self.folders = folders

    def search(self, query: str, page: int, limit: int) -> dict:
        """Return one stable, one-based page of matching workspace paths."""
        if page < 1 or not 1 <= limit <= 10:
            raise ValueError("Use page >= 1 and limit between 1 and 10")
        if not self.folders or any(not name.strip() for name in self.folders):
            raise ValueError("Select at least one overlay folder")
        words = query.casefold().split()
        root = self.workspace.root
        matches = set()
        for name in self.folders:
            folder = self.workspace.contained(root / name)
            if not folder.is_dir():
                raise ValueError(f"Overlay folder not found: {name}")
            for base, dirs, files in os.walk(folder):
                parent = Path(base)
                dirs[:] = [d for d in dirs if (parent / d).resolve() == parent / d]
                for filename in files:
                    path = parent / filename
                    if path.suffix.lower() not in self.suffixes or path.is_symlink():
                        continue
                    relative = path.relative_to(root).as_posix()
                    if all(word in relative.casefold() for word in words) and path.is_file():
                        matches.add(self.workspace.contained(path).relative_to(root).as_posix())
        paths = sorted(matches, key=lambda p: (p.casefold(), p))
        start = (page - 1) * limit
        results = []
        for relative in paths[start:start + limit]:
            path = Path(relative)
            kind = {".png": "image", ".ass": "subtitle"}.get(path.suffix.lower(), "video")
            results.append({
                "provider": "local", "asset_id": f"local:{relative}", "title": path.stem, "path": relative,
                "kind": kind, "license": None,
            })
        return {"results": results, "next_page": page + 1 if start + limit < len(paths) else None}

    def _path(self, key: str) -> str:
        """Accept only workspace-relative keys from the local namespace."""
        path = Path(key)
        if path.anchor or ".." in path.parts or ":" in key:
            raise ValueError("Expected a workspace-relative local overlay ID")
        ws = self.workspace
        source = ws.video(key, allow_generated=True) if path.suffix.lower() in VIDEO_SUFFIXES else ws.overlay(key)
        return source.relative_to(ws.root).as_posix()

    def inspect(self, key: str, frames: int) -> dict:
        """Sample a local candidate without importing it."""
        return inspect_overlay(self.workspace, self._path(key), frames)

    def import_asset(self, key: str) -> dict:
        """Register path provenance once, leaving local media in place."""
        relative = self._path(key)
        record = {"asset_id": f"local:{relative}", "provider": "local", "path": relative, "license": None}
        root = self.workspace.root
        name = digest_json(record["asset_id"]) + ".json"
        target = self.workspace.contained(root / "output" / "mcp" / "overlay_imports" / name)
        try:
            write_json_atomic(target, record, overwrite=False)
        except FileExistsError:
            if json.loads(target.read_text(encoding="utf-8")) != record:
                raise ValueError("Conflicting local overlay import record") from None
        return {**record, "metadata_path": target.relative_to(root).as_posix()}


def _video_samples(path: Path, frames: int, info: dict):
    """Decode the frame active at each interval midpoint, keeping actual PTS."""
    import av

    with av.open(str(path), options={"protocol_whitelist": "file"}) as media:
        video = next((v for v in media.streams.video if not (v.disposition & av.stream.Disposition.attached_pic)), None)
        if video is None:
            raise ValueError("No video stream")
        duration = (float(video.duration * video.time_base) if video.duration
                    else (media.duration or 0) / av.time_base)
        if duration <= 0:
            raise ValueError("No usable overlay duration")
        info.update(width=video.width, height=video.height, duration_seconds=duration,
                    fps=float(video.average_rate) if video.average_rate else None,
                    has_audio=bool(media.streams.audio))
        origin = video.start_time or 0
        count = min(frames, video.frames or frames)
        previous = None
        for i in range(count):
            target = origin + int(duration * (i + 0.5) / count / float(video.time_base))
            media.seek(target, stream=video)
            chosen = None
            for frame in media.decode(video):
                if frame.pts is None:
                    continue
                if frame.pts > target and chosen is not None:
                    break
                chosen = frame
                if frame.pts >= target:
                    break
            if chosen is None:
                raise ValueError("No frame decoded at the requested overlay time")
            if chosen.pts == previous:
                continue
            previous = chosen.pts
            alpha = any(c.is_alpha for c in chosen.format.components)
            info["has_alpha"] = info["has_alpha"] or alpha
            if any(k.lower() == "alpha_mode" and v == "1" for k, v in video.metadata.items()) and not alpha:
                raise ValueError("Video declares alpha but the decoder did not expose it")
            yield float((chosen.pts - origin) * video.time_base), Image.fromarray(chosen.to_ndarray(format="rgba"))


def _ass_samples(path: Path, frames: int, info: dict):
    """Sample event interiors on the script clock, skipping gaps between cues."""
    import av

    script = path.read_text(encoding="utf-8-sig")
    axes = {a.upper(): int(v) for a, v in re.findall(r"(?im)^\s*PlayRes([XY])\s*:\s*(\d+)", script)}
    w, h = axes.get("X", 384), axes.get("Y", 288)
    if not 0 < w <= 16384 or not 0 < h <= 16384:
        raise ValueError("Invalid ASS canvas")
    with av.open(str(path), format="ass") as media:
        events = sorted((float(p.pts * p.time_base), float(p.duration * p.time_base))
                        for p in media.demux() if p.pts is not None and p.duration and p.duration > 0)
    if not events:
        raise ValueError("Expected at least one timed ASS event")
    info.update(width=w, height=h, duration_seconds=max(t + d for t, d in events), has_alpha=True)
    scale = min(640 / w, 640 / h, 1)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    times = set()
    for i in range(frames):
        index, fraction = divmod((i + 0.5) * len(events) / frames, 1)
        start, length = events[int(index)]
        times.add(int((start + length * fraction) * 1000))
    stamps = sorted(times)
    pts = str(stamps[-1])
    for i in reversed(range(len(stamps) - 1)):
        pts = f"if(eq(N,{i}),{stamps[i]},{pts})"
    # Render on black and white to recover alpha even for semitransparent text.
    graph = (f"trim=end_frame={len(stamps)},setpts='{pts}',format=gbrp,split[a][b];"
             "[a]ass=sample.ass[dark];[b]negate,ass=sample.ass[light];[dark][light]vstack,format=rgb24")
    with TemporaryDirectory() as work:
        (Path(work) / "sample.ass").write_text(script, encoding="utf-8")
        raw = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            f"color=black:s={size[0]}x{size[1]}:r=1000,format=rgb24",
            "-vf", graph, "-fps_mode", "passthrough", "-f", "rawvideo", "-",
        ], cwd=work, capture_output=True, timeout=15, check=True).stdout
    half = size[0] * size[1] * 3
    if len(raw) != len(stamps) * half * 2:
        raise ValueError("Incomplete ASS preview")
    for i, ms in enumerate(stamps):
        offset = 2 * i * half
        dark = Image.frombytes("RGB", size, raw[offset:offset + half])
        light = Image.frombytes("RGB", size, raw[offset + half:offset + 2 * half])
        alpha = ImageChops.invert(ImageChops.difference(light, dark).getchannel("G"))
        yield ms / 1000, Image.merge("RGBa", (*dark.split(), alpha)).convert("RGBA")


def _sheet(samples: list, screen: bool) -> bytes:
    """Show normal compositing on a checkerboard or Screen on a blue background."""
    cols = min(3, len(samples))
    sheet = Image.new("RGB", (cols * 336, ((len(samples) + cols - 1) // cols) * 264), "#191c23")
    draw = ImageDraw.Draw(sheet)
    for i, (time, image) in enumerate(samples):
        x, y = i % cols * 336, i // cols * 264
        label = "Screen" if screen else "Normal"
        draw.text((x + 8, y + 4), f"{label}   {time:.3f} s", fill="white")
        if screen:
            tile = ImageChops.screen(image.convert("RGB"), Image.new("RGB", image.size, "#365476"))
        else:
            checker = Image.new("L", (2, 2))
            checker.putdata([114, 175, 175, 114])
            bg = Image.new("L", image.size)
            pattern = checker.resize((24, 24), Image.Resampling.NEAREST)
            for row in range(0, image.height, 24):
                for col in range(0, image.width, 24):
                    bg.paste(pattern, (col, row))
            tile = Image.composite(image.convert("RGB"), bg.convert("RGB"), image.getchannel("A"))
        sheet.paste(tile, (x + (336 - tile.width) // 2, y + 20 + (244 - tile.height) // 2))
    buffer = BytesIO()
    sheet.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def inspect_overlay(workspace: Workspace, path: str, frames: int) -> dict:
    """Return metadata and labelled JPEGs without writing to the workspace."""
    if type(frames) is not int or not 1 <= frames <= 16:
        raise ValueError("Expected 1 to 16 frames")
    suffix = Path(path).suffix.lower()
    source = workspace.video(path, allow_generated=True) if suffix in VIDEO_SUFFIXES else workspace.overlay(path)
    info = dict(path=source.relative_to(workspace.root).as_posix(), fps=None, duration_seconds=None,
                has_audio=False, has_alpha=False, sampled_transparency=False)
    if suffix == ".png":
        with Image.open(source, formats=("PNG",)) as png:
            info.update(width=png.width, height=png.height, kind="image",
                        has_alpha="A" in png.getbands() or "transparency" in png.info)
            images = [(0.0, png.convert("RGBA"))]
    elif suffix == ".ass":
        info["kind"] = "subtitle"
        images = _ass_samples(source, frames, info)
    else:
        info["kind"] = "video"
        images = _video_samples(source, frames, info)

    samples = []
    for time, image in images:
        if image.getchannel("A").getextrema()[0] < 255:
            info["sampled_transparency"] = True
        image.thumbnail((320, 236))
        samples.append((time, image))
    info["sampled_times"] = [t for t, _ in samples]
    info["sheets"] = [_sheet(samples, False)]
    info["suggested_blend"] = "normal" if info["sampled_transparency"] else None
    if not info["sampled_transparency"]:
        dark = sum(sum(im.convert("L").histogram()[:24]) for _, im in samples)
        total = sum(im.width * im.height for _, im in samples)
        if dark >= 0.65 * total and any(im.convert("L").getextrema()[1] > 64 for _, im in samples):
            info["suggested_blend"] = "screen"
            info["sheets"].append(_sheet(samples, True))
    return info
