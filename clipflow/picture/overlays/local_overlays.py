"""Search local paths and inspect selected visual assets on demand."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from clipflow.core.files import digest_json, write_json_atomic
from clipflow.core.workspace import STILL_SUFFIXES, Workspace
from clipflow.picture.overlays.assets import entries, matches_labels, materialize, still


class LocalOverlays:
    """Search visual assets inside the workspace."""

    def __init__(self, workspace: Workspace, folders: list[str] | None = None):
        self.workspace = workspace
        self.folders = folders

    def search(self, query: str, page: int, limit: int) -> dict:
        """Return one stable, one-based page of matching workspace paths."""
        if page < 1 or not 1 <= limit <= 10:
            raise ValueError("Use page >= 1 and limit between 1 and 10")
        words = query.casefold().split()
        rows = [row for row in entries(self.workspace, self.folders)
                if matches_labels(row, words)]
        start = (page - 1) * limit
        return {"results": rows[start:start + limit], "next_page": page + 1 if start + limit < len(rows) else None}

    def _path(self, key: str) -> str:
        """Keep library references portable and reject arbitrary filesystem IDs."""
        if key.startswith(("shared:", "project:")):
            self.workspace.visual_asset(key)
            return key
        provider, _, key = key.partition(":")
        if provider != "local" or not key:
            raise ValueError("Unknown overlay provider or invalid asset ID")
        if key.startswith(("shared:", "project:")):
            raise ValueError("Use the original shared asset ID")
        path = Path(key)
        if path.anchor or ".." in path.parts or ":" in key:
            raise ValueError("Expected a workspace-relative local overlay ID")
        return self.workspace.visual_asset(key).relative_to(self.workspace.root).as_posix()

    def inspect(self, key: str, frames: int) -> dict:
        """Sample a local candidate without importing it."""
        return inspect_overlay(self.workspace, self._path(key), frames)

    def import_asset(self, key: str) -> dict:
        """Record the original reference and a portable project path for the selected revision."""
        reference = self._path(key)
        root = self.workspace.root
        relative = materialize(self.workspace, reference).relative_to(root).as_posix()
        asset_id = reference if reference.startswith(("shared:", "project:")) else "local:" + reference
        record = {"asset_id": asset_id, "provider": "local", "path": relative, "license": None}
        name = digest_json(asset_id if relative == reference else [asset_id, relative]) + ".json"
        target = self.workspace.contained(root / "output" / "mcp" / "overlay_imports" / name)
        try:
            write_json_atomic(target, record, overwrite=False)
        except FileExistsError:
            if json.loads(target.read_text(encoding="utf-8")) != record:
                raise ValueError("Conflicting local overlay import record") from None
        return {**record, "metadata_path": target.relative_to(root).as_posix()}


def video_samples(path: Path, frames: int, info: dict):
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
    source = workspace.visual_asset(path)
    ref = path if path.startswith(("shared:", "project:")) else source.relative_to(workspace.root).as_posix()
    info: dict[str, Any] = dict(path=ref, fps=None, duration_seconds=None,
                has_audio=False, has_alpha=False, sampled_transparency=False)
    if suffix in STILL_SUFFIXES:
        image = still(source)
        info.update(width=image.width, height=image.height, kind="image", has_alpha="A" in image.getbands())
        images = [(0.0, image.convert("RGBA"))]
    else:
        info["kind"] = "video"
        images = video_samples(source, frames, info)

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
