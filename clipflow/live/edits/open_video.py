"""Start an edit from a video of the user."""

import json
import shutil
import tempfile
import time
from pathlib import Path

from clipflow.core import processes
from clipflow.core.files import write_json_atomic
from clipflow.core.workspace import VIDEO_SUFFIXES
from clipflow.live.edits import projects as live_projects
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import active_files, publish, revisions

OPENED = "The video opened in the player as the starting version."


def open_video(source: Path, folder: Path) -> Path:
    """Start a V0 session, preserving older snapshots. Reopening the same source keeps its session."""
    import av

    source = source.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("Choose a local MP4, M4V, MOV, MKV, WebM or AVI video.")
    folder.mkdir(parents=True, exist_ok=True)
    session = folder / ".session.json"
    key = revision_key(source)
    previous = revisions(folder)
    if session.is_file():
        data = json.loads(session.read_text(encoding="utf8"))
        active = active_files(folder, previous)
        if data.get("input"):
            history = folder / ".imports.json"
            imports = json.loads(history.read_text(encoding="utf8")) if history.is_file() else {}
            imports[data["input"]] = dict(initial=data["initial"], revisions=list(active))
            write_json_atomic(history, imports)
            saved = imports.get(key, {})
            for item in previous.values():
                if item.name != saved.get("initial"):
                    continue
                if data["input"] != key:
                    now = time.time()
                    hidden = [r for r in previous if r not in saved["revisions"]]
                    live_projects.archive(folder)
                    write_json_atomic(session, dict(title=source.stem, previous=hidden, input=key,
                                                    initial=item.name, started=now, updated=now, message="Reopened"))
                return item
    with av.open(str(source), options={"protocol_whitelist": "file"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        # Rotated phone footage needs a rendered copy with the displayed dimensions.
        compatible = (stream.codec_context.name == "h264"
                      and stream.codec_context.pix_fmt in ("yuv420p", "yuvj420p")
                      and (not movie.streams.audio or movie.streams.audio[0].codec_context.name == "aac")
                      and not getattr(next(movie.decode(stream), None), "rotation", 0))
    live_projects.archive(folder)  # Before the copy, which would join the old session.
    if compatible and source.suffix.lower() == ".mp4":
        snapshot = publish(source, folder, why=OPENED)
    else:
        if not shutil.which("ffmpeg"):
            raise ValueError("This video needs FFmpeg for a playback copy. Install FFmpeg and add it to PATH.")
        with tempfile.TemporaryDirectory(prefix="live-import-") as tmp:
            output = Path(tmp) / "V0.mp4"

            def convert(*codecs: str) -> bool:
                result = processes.run([
                    "ffmpeg", "-nostdin", "-y", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
                    "-map", "0:v:0", "-map", "0:a:0?", *codecs, "-movflags", "+faststart", str(output),
                ], capture_output=True, creationflags=processes.HIDDEN)
                return result.returncode == 0

            copied = compatible and source.suffix.lower() in (".mov", ".m4v", ".mkv") and convert("-c", "copy")
            if not copied and not convert(
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "17", "-preset", "veryfast", "-fps_mode", "passthrough", "-c:a", "aac",
            ):
                raise ValueError("FFmpeg could not prepare a local playback copy.")
            snapshot = publish(output, folder, why=OPENED)
    now = time.time()
    write_json_atomic(session, dict(title=source.stem, previous=list(previous), input=key,
                                    initial=snapshot.name, started=now, updated=now, message="V0 ready"))
    return snapshot
