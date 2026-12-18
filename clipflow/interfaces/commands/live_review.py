"""Serve local review operations to the native player over its private process pipe."""

import json
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

from clipflow.application import live_feedback
from clipflow.application.live_activity import revision_key
from clipflow.application.live_media import publish, revisions, session_files
from clipflow.infrastructure.json_io import write_json_atomic


def open_video(source: Path, folder: Path) -> Path:
    """Start a V0 session, preserving older snapshots. Reopening the same source keeps its session."""
    import av

    source = source.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}:
        raise ValueError("Choose a local MP4, M4V, MOV, MKV, WebM or AVI video.")
    folder.mkdir(parents=True, exist_ok=True)
    session = folder / ".session.json"
    key = revision_key(source)
    previous = revisions(folder)
    if session.is_file():
        data = json.loads(session.read_text(encoding="utf8"))
        active = session_files(folder)
        if data.get("input"):
            history = folder / ".imports.json"
            imports = json.loads(history.read_text(encoding="utf8")) if history.is_file() else {}
            imports[data["input"]] = dict(initial=data["initial"], revisions=list(active))
            write_json_atomic(history, imports)
            saved = imports.get(key, {})
            for item in previous.values():
                if item.name == saved.get("initial") and data["input"] == key:
                    return item
                if item.name == saved.get("initial"):
                    now = time.time()
                    hidden = [r for r in previous if r not in saved["revisions"]]
                    write_json_atomic(session, dict(title=source.stem, previous=hidden, input=key,
                                                    initial=item.name, started=now, updated=now, message="Reopened"))
                    return item
    with av.open(str(source), options={"protocol_whitelist": "file"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        direct = (source.suffix.lower() == ".mp4" and stream.codec_context.name == "h264"
                  and stream.codec_context.pix_fmt in ("yuv420p", "yuvj420p")
                  and (not movie.streams.audio or movie.streams.audio[0].codec_context.name == "aac"))
    if direct:
        snapshot = publish(source, folder)
    else:
        with tempfile.TemporaryDirectory(prefix="live-import-") as tmp:
            output = Path(tmp) / "V0.mp4"
            result = subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
                "-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "veryfast",
                "-fps_mode", "passthrough", "-c:a", "aac", "-movflags", "+faststart", str(output),
            ], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode:
                raise ValueError("FFmpeg could not prepare a local playback copy.")
            snapshot = publish(output, folder)
    now = time.time()
    write_json_atomic(session, dict(title=source.stem, previous=list(previous), input=key,
                                    initial=snapshot.name, started=now, updated=now, message="V0 ready"))
    return snapshot


class FrameIndex:
    """Index MP4 presentation timestamps and decode the requested frame from its preceding keyframe."""

    def __init__(self, path):
        import av

        self.path = path
        with av.open(str(path)) as movie:
            stream = movie.streams.video[0]
            origin = stream.start_time or 0
            self.pts = sorted(p.pts for p in movie.demux(stream) if p.pts is not None and p.pts >= origin)
            if not self.pts or len(set(self.pts)) != len(self.pts):
                raise ValueError("Cannot establish a unique video frame clock.")
            self.times = [float((p - origin) * stream.time_base) for p in self.pts]
            self.fps = float(stream.average_rate or stream.guessed_rate or 1)
            self.duration = max(self.times[-1] + 1 / self.fps, float((stream.duration or 0) * stream.time_base))

    def metadata(self):
        fixed = all(abs(t - i / self.fps) < 0.00001 for i, t in enumerate(self.times))
        return dict(count=len(self.times), fps=self.fps, times=None if fixed else self.times, duration=self.duration)

    def image(self, index, target):
        """Decode by presentation timestamp, including reordered B-frames."""
        import av
        import cv2

        pts = self.pts[index]
        with av.open(str(self.path)) as movie:
            stream = movie.streams.video[0]
            movie.seek(pts, stream=stream, backward=True)
            for frame in movie.decode(stream):
                if frame.pts == pts:
                    pixels = frame.to_ndarray(format="bgr24")
                    rotation = getattr(frame, "rotation", 0) % 360
                    if rotation:
                        import numpy as np

                        pixels = np.rot90(pixels, int(rotation // 90))
                    ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if ok:
                        target.write_bytes(data.tobytes())
                        return
                    break
        raise ValueError("Frame could not be decoded.")


def _navigation(folder, path, clock):
    info = live_feedback.read_navigation(path)
    if not info and folder.name == "live" and folder.parent.name == "output":
        # Recover project links for snapshots created before the navigation sidecar existed.
        for original in (folder.parent / "mcp").glob("project-*/preview.mp4"):
            alias = folder / f".origin-{revision_key(original)}.json"
            if alias.is_file() and not alias.is_symlink() and json.loads(alias.read_text(encoding="utf8")) == revision_key(path):
                info = live_feedback.navigation(original)
                break
    if info.get("frames") != len(clock.times) or abs(info.get("fps", 0) - clock.fps) > 0.001:
        return {}
    return info


class ReviewSession:
    """Limit interactive requests to current snapshots and explicit user imports."""

    def __init__(self, folder, tmp):
        self.folder = folder
        self.tmp = tmp
        self.load = lru_cache(maxsize=3)(self._load)
        self.opening = threading.Lock()

    def _load(self, revision, path):
        clock = FrameIndex(path)
        return clock, _navigation(self.folder, path, clock)

    def execute(self, request):
        action = request["action"]
        if action == "open":
            path = open_video(Path(request["path"]), self.folder)
            return dict(opened=path.name)
        revision = request["revision"]
        path = session_files(self.folder).get(revision)
        if not path:
            raise ValueError("This revision is no longer active.")
        clock, info = self.load(revision, path)
        if action in ("frame", "add"):
            start = request["frame"]
            end = request.get("end", start)
            if not 0 <= start <= end < len(clock.pts):
                raise ValueError("Frame outside this cut.")
            if action == "frame":
                clock.image(start, self.tmp / f"{request['seq']}.png")
                return dict(frame=start)
            live_feedback.add(self.folder, revision, request["text"], start, end,
                              clock.times[start], clock.times[end], info)
        elif action == "decision":
            live_feedback.update(self.folder, request["id"], request["version"], request["status"], user=True)
        elif action not in ("load", "notes"):
            raise ValueError("Unknown review command.")
        result = dict(notes=live_feedback.notes(self.folder, info=info))
        if action == "load":
            result.update(clock.metadata(), cuts=info.get("cuts", []))
        return result

    def answer(self, request):
        """Write one response. A failed request or write must not stop later ones."""
        try:
            result = self.execute(request)
        except Exception as exc:
            result = dict(error=str(exc)[:240] or type(exc).__name__)
        try:
            write_json_atomic(self.tmp / f"{request['seq']}.json", result)
        except OSError:
            pass  # The player times out unanswered requests.

    def _open(self, request):
        with self.opening:
            self.answer(request)

    def serve(self, pipe):
        """Consume requests in order. Return JSON via the launcher's private temporary folder.

        Imports run beside navigation because FFmpeg may need minutes; they are serialized.
        """
        for line in pipe:
            try:
                request = json.loads(line)
                request["seq"] = int(request["seq"])
            except (ValueError, KeyError, TypeError):
                continue
            if request.get("action") == "open":
                threading.Thread(target=self._open, args=(request,), daemon=True).start()
            else:
                self.answer(request)
