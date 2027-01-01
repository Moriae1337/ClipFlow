"""Find overlay files, show samples of one and pin it to the project."""

import json
import os
import shutil
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Optional

import av
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

from clipflow.core import project_folder
from clipflow.core.files import file_digest, publish_new
from clipflow.core.paths import asset_directory
from clipflow.core.workspace import STILL_SUFFIXES, VIDEO_SUFFIXES, VISUAL_ROOTS, Workspace

SUFFIXES = STILL_SUFFIXES | VIDEO_SUFFIXES
LIBRARY_PREFIXES = ("shared:", project_folder.PREFIX)


def roots(ws: Workspace, folders: Optional[list[str]] = None) -> Iterator[tuple[Path, str, str]]:
    """Yield the chosen project folder before shared libraries, or only the folders named explicitly.

    Rows are `(folder, kind, prefix)`. A missing override never falls back to another disk.
    """
    if folders is not None and (not folders or any(not f.strip() for f in folders)):
        raise ValueError("Select at least one overlay folder")
    local, prefix = project_folder.local_media(ws.root, "overlays")
    names = folders if folders is not None else [
        *([prefix] if local.is_dir() else []), *("shared:" + k for k in VISUAL_ROOTS)]
    for name in names:
        if name.startswith(project_folder.PREFIX):
            folder: Optional[Path]
            _, folder = project_folder.resolve(name)
            if folder.is_dir():
                yield folder, "project", name.partition("/")[0]
            elif folders is not None:
                raise ValueError(f"Overlay folder not found: {name}")
            continue
        shared = name.startswith("shared:")
        if shared:
            kind = name[7:]
            if kind not in VISUAL_ROOTS:
                raise ValueError("Unknown shared visual library")
            try:
                folder = asset_directory(kind)
            except (OSError, ValueError):
                if folders is not None:
                    raise
                continue
        else:
            folder = ws.contained(ws.root / name)
            kind = "assets" if folder.is_relative_to(ws.root / "assets") else "overlays"
        if (
            not folder
            or not folder.is_dir()
            or folder.resolve() != folder
            or (not shared and folder != ws.root / name)
        ):
            if folders is not None:
                raise ValueError(f"Overlay folder not found: {name}")
            continue
        yield folder, kind, name.partition("/")[0] if shared else ""


def _read_record(file: Path, visited: Optional[set[Path]]) -> dict:
    """Read a small JSON object, or return an empty one for anything unusable."""
    try:
        if file.is_symlink() or not file.is_file() or file.resolve() != file:
            return {}
        if visited is not None:
            visited.add(file)
        with file.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            return {}
        record = json.loads(data.decode("utf-8-sig"))
        return record if isinstance(record, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _label(value: Any, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) and value.isprintable() else ""


def _metadata(path: Path, visited: Optional[set[Path]]) -> dict:
    """Read bounded search labels only. Metadata never controls paths or licensing."""
    info = _read_record(path.with_name(path.name + ".json"), visited)
    provider = _read_record(path.with_name("source.json"), visited) if path.name == "clip.mp4" else {}
    if provider.get("provider") != "pixabay":
        provider = {}
    tags = info.get("tags")
    if not isinstance(tags, list):
        tags = []
    tags = [_label(t, 48) for t in tags[:16]]
    description = " ".join(filter(None, [
        _label(info.get("description"), 400), _label(provider.get("title"), 400)
    ]))
    result: dict[str, Any] = {}
    if title := _label(info.get("title"), 100) or _label(provider.get("display_title"), 100):
        result["title"] = title
    if description:
        result["description"] = description
    if any(tags):
        result["tags"] = [t for t in tags if t]
    if blend_mode := _label(info.get("blend_mode"), 24):
        result["blend_mode"] = blend_mode
    if provider:
        result["source_provider"] = "pixabay"
        result["license_verified"] = False
    return result


def _origin(folder: Path, prefix: str) -> Path:
    """Return the folder a reference with this prefix starts from, also when only a subfolder is listed."""
    return project_folder.resolve(prefix)[0] if prefix.startswith(project_folder.PREFIX) else folder


def entries(
    ws: Workspace, folders: Optional[list[str]] = None, *, visited: Optional[set[Path]] = None
) -> list[dict]:
    """List overlay files with the same portable ids and order for Live and MCP.

    Args:
        visited: Receives every folder and label file read, so a caller can notice changes.
    """
    found: dict[Path, dict] = {}
    for folder, collection, prefix in roots(ws, folders):
        origin = _origin(folder, prefix) if prefix else ws.root
        for base, dirs, files in os.walk(folder):
            parent = Path(base)
            if visited is not None:
                visited.add(parent)
            dirs[:] = [
                d for d in dirs
                if not d.startswith("." if collection == "project" else ".overlay-stage-") and (parent / d).resolve() == parent / d
            ]
            names = set(files)
            for filename in files:
                path = parent / filename
                ext = path.suffix.lower()
                if ext not in SUFFIXES or path in found or not path.is_file() or path.resolve() != path:
                    continue
                relative = path.relative_to(origin).as_posix()
                if ":" in relative or "\\" in relative:
                    continue
                ref = f"{prefix}/{relative}" if prefix else relative
                group = collection
                if collection == "project":
                    group = "assets" if relative.startswith("assets/") else "overlays"
                kind = "image" if ext in STILL_SUFFIXES else "video"
                found[path] = dict(
                    provider="local",
                    asset_id=ref if prefix else "local:" + ref,
                    path=ref,
                    title=path.stem,
                    kind=kind,
                    license=None,
                    scope="shared" if prefix.startswith("shared:") else "project",
                    collection=group,
                )
                if filename + ".json" in names or (filename == "clip.mp4" and "source.json" in names):
                    found[path].update(_metadata(path, visited))
    return sorted(found.values(), key=lambda r: (r["path"].casefold(), r["path"]))


def still(path: Path) -> Image.Image:
    """Decode a single image with its EXIF orientation and transparency."""
    formats = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
    with Image.open(path, formats=(formats[path.suffix.lower()],)) as image:
        if getattr(image, "is_animated", False):
            raise ValueError("Use a video for animated images.")
        alpha = "A" in image.getbands() or "transparency" in image.info
        return ImageOps.exif_transpose(image).convert("RGBA" if alpha else "RGB")


def _video_samples(path: Path, frames: int, info: dict) -> Iterator[tuple[float, Image.Image]]:
    """Decode the frame active at each interval midpoint, keeping actual PTS, and complete `info`."""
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


def _sheet(samples: list[tuple[float, Image.Image]], screen: bool) -> bytes:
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
    ref = path if path.startswith(LIBRARY_PREFIXES) else source.relative_to(workspace.root).as_posix()
    info: dict[str, Any] = dict(path=ref, fps=None, duration_seconds=None,
                has_audio=False, has_alpha=False, sampled_transparency=False)
    if suffix in STILL_SUFFIXES:
        image = still(source)
        info.update(width=image.width, height=image.height, kind="image", has_alpha="A" in image.getbands())
        images: Iterable[tuple[float, Image.Image]] = [(0.0, image.convert("RGBA"))]
    else:
        info["kind"] = "video"
        images = _video_samples(source, frames, info)

    samples = []
    for time, image in images:
        if np.asarray(image)[..., 3].min() < 255:
            info["sampled_transparency"] = True
        image.thumbnail((320, 236))
        samples.append((time, image))
    info["sampled_times"] = [t for t, _ in samples]
    info["sheets"] = [_sheet(samples, False)]
    info["suggested_blend"] = "normal" if info["sampled_transparency"] else None
    if not info["sampled_transparency"]:
        dark = sum(sum(im.convert("L").histogram()[:24]) for _, im in samples)
        total = sum(im.width * im.height for _, im in samples)
        if dark >= 0.65 * total and any(np.asarray(im.convert("L")).max() > 64 for _, im in samples):
            info["suggested_blend"] = "screen"
            info["sheets"].append(_sheet(samples, True))
    return info


def materialize(ws: Workspace, reference: str) -> Path:
    """Keep native project files in place and pin shared or converted media by content."""
    path = ws.visual_asset(reference)
    ext = path.suffix.lower()
    convert = ext in STILL_SUFFIXES - {".png"}
    if not convert and not reference.startswith(LIBRARY_PREFIXES):
        return path
    folder = ws.root / ".clipflow-library" / "visual-media"
    if ws.contained(folder) != folder:
        raise ValueError("Redirected visual media store")
    folder.mkdir(parents=True, exist_ok=True)
    # Repeated renders should not copy a large file for every blend mode.
    digest = None if convert else file_digest(path)
    if digest:
        existing = folder / (digest + ext)
        if existing.exists() and not existing.is_symlink() and ws.contained(existing) == existing:
            if file_digest(existing) != digest:
                raise ValueError("Modified visual media copy")
            return existing
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        staging = Path(temp.name)
    try:
        if convert:
            still(path).save(staging, format="PNG")
            ext = ".png"
        else:
            shutil.copyfile(path, staging)
        copied = file_digest(staging)
        if digest and digest != copied:
            raise ValueError("Shared visual media changed during import")
        digest = copied
        target = folder / (digest + ext)
        if ws.contained(target) != target or target.is_symlink():
            raise ValueError("Redirected visual media file")
        try:
            publish_new(staging, target)
        except FileExistsError:
            if file_digest(target) != digest:
                raise ValueError("Modified visual media copy") from None
        return target
    finally:
        staging.unlink(missing_ok=True)
