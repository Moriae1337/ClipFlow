"""Deliver a finished MP4 without overwriting existing work."""

import hashlib
import re
from pathlib import PureWindowsPath

from clipflow.core.workspace import Workspace


def _facts(media) -> dict:
    """Describe the streams of an open file, which agents otherwise read with ffprobe."""
    video = media.streams.video[0]
    facts = dict(seconds=round(media.duration / 1_000_000, 3) if media.duration else None, video=dict(
        codec=video.codec_context.name, size=[video.width, video.height], fps=round(float(video.average_rate or 0), 3),
        frames=video.frames))
    if media.streams.audio:
        sound = media.streams.audio[0]
        facts["audio"] = dict(codec=sound.codec_context.name, rate=sound.rate, channels=sound.channels)
    return facts


def copy_mp4(workspace: Workspace, video: str, filename: str, folder: str) -> dict:
    """Copy a finished MP4 to its place without changing the original review record, and describe the copy."""
    import av

    if folder not in ("output/final", "."):
        raise ValueError("Deliver to output/final or the workspace root")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9 _-]{0,119}\.mp4", filename):
        raise ValueError("Use a plain MP4 filename with letters, digits, spaces, hyphens or underscores")
    output = workspace.root / "output"
    source = workspace.video(video, allow_generated=True)
    if (not any(source.is_relative_to(output / name) for name in ("mcp", "work")) or source.suffix.lower() != ".mp4"
            or workspace.contained(output) != output or PureWindowsPath(filename).is_reserved()):
        raise ValueError("Use an MP4 under output/mcp or output/work and a non-reserved destination name")
    destination = workspace.contained(workspace.root / folder)
    destination.mkdir(exist_ok=True)
    target = destination / filename
    digest = hashlib.sha256()
    with source.open("rb") as reader:
        with av.open(reader, format="mp4") as media:
            if not media.streams.video:
                raise ValueError("Expected a video stream")
            facts = _facts(media)
        reader.seek(0)
        with target.open("xb") as writer:
            try:
                while chunk := reader.read(1024 * 1024):
                    writer.write(chunk)
                    digest.update(chunk)
                writer.flush()
            except BaseException:
                writer.close()
                target.unlink(missing_ok=True)
                raise
    return {"output": target.relative_to(workspace.root).as_posix(), "sha256": digest.hexdigest(),
            "bytes": target.stat().st_size, **facts}
