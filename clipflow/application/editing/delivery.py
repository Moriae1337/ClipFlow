"""Copy a workspace render without re-encoding it."""

import hashlib
from pathlib import PureWindowsPath

from pydantic import BaseModel, Field

from clipflow.application.mcp.workspace import Workspace


class Delivery(BaseModel, extra="forbid"):
    video: str
    filename: str = Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9 _-]{0,119}\.mp4$")


def deliver(workspace: Workspace, request: Delivery) -> dict:
    """Create a new MP4 in output without changing the original review record."""
    import av

    output = workspace.root / "output"
    source = workspace.video(request.video, allow_generated=True)
    if (not source.is_relative_to(output / "mcp") or source.suffix.lower() != ".mp4"
            or workspace.contained(output) != output or PureWindowsPath(request.filename).is_reserved()):
        raise ValueError("Use an MP4 under output/mcp and a non-reserved destination name")
    target = output / request.filename
    digest = hashlib.sha256()
    with source.open("rb") as reader:
        with av.open(reader, format="mp4") as media:
            if not media.streams.video:
                raise ValueError("Expected a video stream")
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
    return {"output": target.relative_to(workspace.root).as_posix(), "sha256": digest.hexdigest()}
