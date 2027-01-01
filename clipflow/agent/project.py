"""Choose the frame format of an edit and deliver its finished video."""

import hashlib
import re
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Any, Literal, Optional

from clipflow.core.files import StagingDirectory, publish_new
from clipflow.core.workspace import Workspace
from clipflow.live.edits import edit_format
from clipflow.live.edits.versions import revisions, workspace_video
from clipflow.live.review.journal import project_folder
from clipflow.picture.rendering.stream_info import probe_stream, shown_size
from clipflow.setup import settings


def _chosen(key: str) -> Optional[str]:
    """Read the saved choice now, so a running agent follows a change without a restart."""
    return settings.chosen(key, settings.current(key)) or None


def saved_quality() -> Optional[int]:
    """Return the export quality saved in Settings, if any."""
    value = _chosen("CLIPFLOW_VIDEO_CRF")
    return None if value is None else int(value)


def frame_format(workspace: Workspace, video: str) -> dict[str, int]:
    """Return the `width`, `height` and `fps` to render an edit of this footage at.

    What the user picked for the edit in Live comes first, then the saved defaults, then the main video itself.
    """
    stream = probe_stream(workspace.video(video, allow_generated=True))
    folder = project_folder(workspace.root, [video])
    size = edit_format.chosen(folder)
    if size is None:
        size = edit_format.fit(shown_size(stream), settings.FULL_HD, enlarge=False)
        if resolution := _chosen("CLIPFLOW_RESOLUTION"):
            size = edit_format.fit(size, settings.resolution_box(int(resolution)))
    footage = min(settings.AUTO_FPS, max(1, round(Fraction(stream["avg_frame_rate"]))))
    fps = edit_format.chosen_rate(folder) or int(_chosen("CLIPFLOW_FPS") or footage)
    return dict(width=size[0], height=size[1], fps=fps)


class LiveFormatMismatch(ValueError):
    """The finished video does not match the format picked in Live."""


def require_live_format(folder: Path, video: Path) -> None:
    """Reject stale or externally rendered files that miss the active edit's explicit choices."""
    size, fps = edit_format.chosen(folder), edit_format.chosen_rate(folder)
    if not size and not fps:
        return
    stream = probe_stream(video)
    if size and shown_size(stream) != size:
        raise LiveFormatMismatch(f"Live requires {edit_format.text(size)}. Render the edit again with cf.Edit.")
    if fps and Fraction(stream["avg_frame_rate"]) != fps:
        raise LiveFormatMismatch(f"Live requires {fps} fps. Render the edit again with cf.Edit.")


def _facts(media: Any) -> dict:
    """Describe the streams of an open file, which agents otherwise read with ffprobe."""
    video = media.streams.video[0]
    facts = dict(seconds=round(media.duration / 1_000_000, 3) if media.duration else None, video=dict(
        codec=video.codec_context.name, size=[video.width, video.height], fps=round(float(video.average_rate or 0), 3),
        frames=video.frames))
    if media.streams.audio:
        sound = media.streams.audio[0]
        facts["audio"] = dict(codec=sound.codec_context.name, rate=sound.rate, channels=sound.channels)
    return facts


def deliver(workspace: Workspace, video: str, filename: str, *,
            folder: Literal["output/final", "."] = "output/final") -> dict:
    """Copy a finished MP4 to its place without overwriting files, and describe the copy."""
    import av

    if folder not in ("output/final", "."):
        raise ValueError("Deliver to output/final or the workspace root")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9 _-]{0,119}\.mp4", filename):
        raise ValueError("Use a plain MP4 filename with letters, digits, spaces, hyphens or underscores")
    output = workspace.root / "output"
    source = workspace_video(workspace, video)
    live = output / "live"
    allowed = any(source.is_relative_to(output / name) for name in ("mcp", "work"))
    if source.parent == live:
        allowed = source in revisions(live).values()
    if (not allowed or source.suffix.lower() != ".mp4"
            or workspace.contained(output) != output or PureWindowsPath(filename).is_reserved()):
        raise ValueError("Use a Live version or an MP4 under output/mcp or output/work and a non-reserved destination name")
    require_live_format(project_folder(workspace.root, [str(source)]), source)
    destination = workspace.contained(workspace.root / folder)
    destination.mkdir(exist_ok=True)
    target = destination / filename
    if target.exists():
        raise FileExistsError(target)
    digest = hashlib.sha256()
    with StagingDirectory(destination, ".delivery-") as staging, source.open("rb") as reader:
        with av.open(reader, format="mp4") as media:
            if not media.streams.video:
                raise ValueError("Expected a video stream")
            facts = _facts(media)
        reader.seek(0)
        pending = Path(staging) / "video.part"
        with pending.open("xb") as writer:
            while chunk := reader.read(1024 * 1024):
                writer.write(chunk)
                digest.update(chunk)
        publish_new(pending, target)
    return {"output": target.relative_to(workspace.root).as_posix(), "sha256": digest.hexdigest(),
            "bytes": target.stat().st_size, **facts}
