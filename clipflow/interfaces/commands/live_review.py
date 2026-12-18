"""Serve local review operations to the native player over its private process pipe."""

import json
import shutil
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

from clipflow.application import live_feedback, live_projects, settings, workspaces
from clipflow.application.live_activity import revision_key
from clipflow.application.live_media import publish, revisions, session_files
from clipflow.infrastructure.json_io import write_json_atomic

REINSTALL = "Reinstall ClipFlow in this environment: uv sync --locked --extra mcp"


def requirements() -> list[dict]:
    """Report what the native player needs. Missing required parts stop it before the window opens."""
    import importlib
    import os
    import sys

    rows = []
    if sys.platform == "win32":
        shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        rows.append(dict(name="Windows PowerShell", required=True, ok=shell.is_file(),
                         detail=str(shell), fix="Enable Windows PowerShell 5.1 or use clipflow live --browser."))
    for module, name in (("av", "PyAV"), ("cv2", "OpenCV"), ("numpy", "NumPy")):
        try:
            version = getattr(importlib.import_module(module), "__version__", "installed")
            rows.append(dict(name=name, required=True, ok=True, detail=str(version), fix=""))
        except Exception as exc:
            rows.append(dict(name=name, required=True, ok=False, detail=str(exc)[:160], fix=REINSTALL))
    ffmpeg = shutil.which("ffmpeg")
    rows.append(dict(name="FFmpeg", required=False, ok=bool(ffmpeg), detail=ffmpeg or "not on PATH",
                     fix="Install FFmpeg and add it to PATH to open MKV, MOV, WebM, AVI and non-H.264 video."))
    return rows


def describe(rows: list[dict]) -> str:
    """Format requirement rows for a console."""
    lines = []
    for row in rows:
        mark = "ok" if row["ok"] else ("MISSING" if row["required"] else "optional, missing")
        lines.append(f"  {row['name']:<18} {mark:<18} {row['detail']}")
        if not row["ok"]:
            lines.append(f"  {'':<18} -> {row['fix']}")
    return "\n".join(lines)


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
                    live_projects.archive(folder)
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
    live_projects.archive(folder)  # Before the copy, which would join the old session.
    if direct:
        snapshot = publish(source, folder)
    else:
        if not shutil.which("ffmpeg"):
            raise ValueError("This video needs FFmpeg for a playback copy. Install FFmpeg and add it to PATH.")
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

    def __init__(self, folder, tmp, base=None, switched=None):
        self.folder = folder
        self.tmp = tmp
        self.base = Path(base or Path.cwd())
        self.switched = switched
        self.load = lru_cache(maxsize=3)(self._load)
        self.opening = threading.Lock()

    def _load(self, revision, path):
        clock = FrameIndex(path)
        return clock, _navigation(self.folder, path, clock)

    def _projects(self):
        rows = live_projects.scan(self.base)
        current = str(self.folder)
        for row in rows:
            row["current"] = row["live"] == current
            if row["kind"] == "live":
                row["session_rows"] = live_projects.sessions(Path(row["live"]))
        if not any(r["current"] for r in rows):
            rows.insert(0, dict(name=self.folder.parent.parent.name or str(self.folder), live=current,
                                kind="live", current=True, hidden=False, versions=len(session_files(self.folder)),
                                open_notes=None, sessions=0, modified=0, agent=None,
                                session_rows=live_projects.sessions(self.folder)))
        return dict(projects=rows, requirements=requirements())

    def _switch(self, request):
        """Change the watched project. Only listed projects can be opened."""
        rows = {r["live"]: r for r in self._projects()["projects"]}
        row = rows.get(request["path"])
        if not row:
            raise ValueError("This project is no longer available.")
        folder = Path(row["live"])
        if row["kind"] == "previews":
            live_projects.seed(Path(row["root"]))
        key = request.get("session")
        if key and not any(s["active"] and s["id"] == key for s in live_projects.sessions(folder)):
            live_projects.restore(folder, key)
        self.folder = folder
        self.load.cache_clear()
        if self.switched:
            self.switched(folder)
        return dict(session=str(folder / ".session.json"), name=row["name"])

    def _settings(self):
        try:
            spaces = workspaces.list_workspaces()
        except (OSError, ValueError) as exc:
            spaces = {"(unreadable)": str(exc)[:160]}
        return dict(settings=settings.describe(), file=str(settings.path()), workspaces=spaces,
                    requirements=requirements())

    def execute(self, request):
        action = request["action"]
        if action == "settings":
            return self._settings()
        if action == "setting":
            settings.save(request["key"], request.get("value") or "")
            return dict(self._settings(), saved=request["key"])
        if action == "open":
            path = open_video(Path(request["path"]), request.get("folder") or self.folder)
            return dict(opened=path.name)
        if action == "projects":
            return self._projects()
        if action == "switch":
            return self._switch(request)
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
                request["folder"] = self.folder  # An import stays in the project where it started.
                threading.Thread(target=self._open, args=(request,), daemon=True).start()
            else:
                self.answer(request)
