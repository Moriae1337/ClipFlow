"""Serve local review operations to the native player over its private process pipe."""

import json
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from clipflow.core import processes
from clipflow.core.files import write_json_atomic
from clipflow.core.project_folder import settings_file
from clipflow.live import descriptions as live_descriptions
from clipflow.live import edit_format, library_previews
from clipflow.live import feedback as live_feedback
from clipflow.live import library_data as live_library
from clipflow.live import projects as live_projects
from clipflow.live.activity import revision_key
from clipflow.live.footage import footage
from clipflow.live.library_data import Meaning
from clipflow.live.library_previews import thumbnail
from clipflow.live.project_files import working_files
from clipflow.live.versions import current_session, publish, revisions, session_files
from clipflow.setup import api_keys, removal, settings, taste

OPENED = "The video opened in the player as the starting version."
REINSTALL = "Reinstall ClipFlow in this environment: uv sync --locked"


def requirements() -> list[dict]:
    """Report what the player needs. Missing required parts stop it before the window opens."""
    import importlib

    rows = []
    try:
        import PySide6
        from PySide6 import QtMultimedia  # noqa: F401

        rows.append(dict(name="PySide6", required=True, ok=True, detail=PySide6.__version__, fix=""))
    except Exception as exc:
        rows.append(dict(name="PySide6", required=True, ok=False, detail=str(exc)[:160],
                         fix="uv sync --locked"))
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
                  and (not movie.streams.audio or movie.streams.audio[0].codec_context.name == "aac")
                  # A playback copy turns a phone's rotated picture upright, so its stored size is the size shown.
                  and not getattr(next(movie.decode(stream), None), "rotation", 0))
    live_projects.archive(folder)  # Before the copy, which would join the old session.
    if direct:
        snapshot = publish(source, folder, why=OPENED)
    else:
        if not shutil.which("ffmpeg"):
            raise ValueError("This video needs FFmpeg for a playback copy. Install FFmpeg and add it to PATH.")
        with tempfile.TemporaryDirectory(prefix="live-import-") as tmp:
            output = Path(tmp) / "V0.mp4"
            result = processes.run([
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
                "-map", "0:v:0", "-map", "0:a:0?", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "veryfast",
                "-fps_mode", "passthrough", "-c:a", "aac", "-movflags", "+faststart", str(output),
            ], capture_output=True, creationflags=processes.HIDDEN)
            if result.returncode:
                raise ValueError("FFmpeg could not prepare a local playback copy.")
            snapshot = publish(output, folder, why=OPENED)
    now = time.time()
    write_json_atomic(session, dict(title=source.stem, previous=list(previous), input=key,
                                    initial=snapshot.name, started=now, updated=now, message="V0 ready"))
    return snapshot


class FrameIndex:
    """Index MP4 presentation timestamps and decode the requested frame from its preceding keyframe."""

    def __init__(self, path):
        import av

        self.path = path
        self._lock = threading.Lock()
        self._cache = OrderedDict()
        self._bytes = 0
        self._decoder = None
        self._detected: Optional[list[int]] = None
        with av.open(str(path)) as movie:
            stream = movie.streams.video[0]
            origin = stream.start_time or 0
            self.pts = sorted(p.pts for p in movie.demux(stream) if p.pts is not None and p.pts >= origin)
            if not self.pts or len(set(self.pts)) != len(self.pts):
                raise ValueError("Cannot establish a unique video frame clock.")
            self.times = [float((p - origin) * stream.time_base) for p in self.pts]
            self.fps = float(stream.average_rate or stream.guessed_rate or 1)
            self.size = stream.width, stream.height
            self.duration = max(self.times[-1] + 1 / self.fps, float((stream.duration or 0) * stream.time_base))

    def metadata(self):
        fixed = all(abs(t - i / self.fps) < 0.00001 for i, t in enumerate(self.times))
        return dict(count=len(self.times), fps=self.fps, times=None if fixed else self.times, duration=self.duration)

    def detect_cuts(self, cancelled: Callable[[], bool]) -> list[int]:
        """Estimate shot starts for short previews without an edit plan, off the playback thread."""
        if self._detected is not None:
            return self._detected
        if cancelled() or self.duration > 120:
            return []
        import av

        from clipflow.source.scenes.cards import InnerCutScan

        scan = InnerCutScan()
        scaler = av.video.reformatter.VideoReformatter()
        indices = {}
        with av.open(str(self.path), options={"protocol_whitelist": "file"}) as movie:
            stream = movie.streams.video[0]
            stream.thread_type, stream.thread_count = "FRAME", 2
            origin = stream.start_time or 0
            index = 0
            for frame in movie.decode(stream):
                if cancelled():
                    return []
                if frame.pts is None or frame.pts < origin:
                    continue
                if index >= len(self.pts) or frame.pts != self.pts[index]:
                    return []
                small = scaler.reformat(frame, width=64, height=36, format="bgr24", interpolation="FAST_BILINEAR")
                scan.add(self.times[index], small.to_ndarray())
                indices[round(self.times[index], 2)] = index  # InnerCutScan reports hundredths of a second.
                index += 1
        self._detected = [indices[t] for t in scan.cuts(0, self.duration, edge=0)]
        return self._detected

    CACHE_BYTES = 96 * 1024 * 1024
    FORWARD_FRAMES = 48  # Decoding on beats seeking when the target is this close ahead.

    def pixels(self, index, cancelled=None):
        """Decode one BGR frame by presentation timestamp, including reordered B-frames.

        Stepping forward continues the open decoder; frames passed on the way are kept in a
        bounded cache. Return `None` if `cancelled()` interrupts decoding between frames.
        """
        import av

        with self._lock:
            if index not in self._cache:
                if self._decoder and self._decoder[2] < index <= self._decoder[2] + self.FORWARD_FRAMES:
                    try:
                        if not self._decode_to(index, cancelled):
                            return None
                    except ValueError:
                        pass  # A broken continuation falls back to a fresh seek.
                if index not in self._cache:
                    self._seek(index)
                    if not self._decode_to(index, cancelled):
                        return None
            frame, _ = self._cache[index]
            self._cache.move_to_end(index)
            if not isinstance(frame, av.VideoFrame):
                return frame
            pixels = frame.to_ndarray(format="bgr24")
            rotation = getattr(frame, "rotation", 0) % 360
            if rotation:
                import numpy as np

                pixels = np.rot90(pixels, int(rotation // 90))
            self._remember(index, pixels, pixels.nbytes)
            return pixels

    def prefetch(self, index):
        """Prepare one forward step only when the decoder is already in position."""
        with self._lock:
            if (not self._decoder or self._decoder[2] != index or index + 1 >= len(self.pts)
                    or index + 1 in self._cache or self.size[0] * self.size[1] * 6 > self.CACHE_BYTES):
                return
            try:
                self._decode_to(index + 1)
                if index in self._cache:
                    self._cache.move_to_end(index)
            except Exception:
                self.close()  # A real request can retry with a fresh decoder.

    def release(self):
        """Keep only the last viewed picture when switching to another version."""
        with self._lock:
            self.close()
            while len(self._cache) > 1:
                self._bytes -= self._cache.popitem(last=False)[1][1]

    def _remember(self, index, frame, size):
        self._bytes -= self._cache.pop(index, (None, 0))[1]
        self._cache[index] = frame, size
        self._bytes += size
        while self._bytes > self.CACHE_BYTES and len(self._cache) > 1:
            self._bytes -= self._cache.popitem(last=False)[1][1]

    def _seek(self, index):
        import av

        if self._decoder:
            movie = self._decoder[0]
        else:
            movie = av.open(str(self.path))
            stream = movie.streams.video[0]
            stream.thread_type = "AUTO"
            stream.thread_count = 8
        stream = movie.streams.video[0]
        movie.seek(self.pts[index], stream=stream, backward=True)
        self._decoder = [movie, movie.decode(stream), -1]

    def _decode_to(self, index, cancelled=None) -> bool:
        from bisect import bisect_left

        target = self.pts[index]
        for frame in self._decoder[1]:
            if frame.pts is None:
                continue
            at = bisect_left(self.pts, frame.pts, 0, index + 1)
            if at > index or self.pts[at] != frame.pts:
                break
            self._decoder[2] = at
            if cancelled is not None and cancelled():
                return False
            # Keep nearby frames in their native format until the viewer actually asks for one.
            if frame.pts == target or (index - at < 12 and at not in self._cache):
                self._remember(at, frame, sum(plane.buffer_size for plane in frame.planes))
            if frame.pts == target:
                return True
        self.close()
        raise ValueError("Frame could not be decoded.")

    def close(self):
        """Release the open decoder; cached frames stay."""
        decoder, self._decoder = getattr(self, "_decoder", None), None
        if decoder:
            decoder[0].close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def image(self, index, target):
        import cv2

        ok, data = cv2.imencode(".png", self.pixels(index), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise ValueError("Frame could not be decoded.")
        target.write_bytes(data.tobytes())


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


def _trash(path: Path) -> bool:
    """Move a folder to the Recycle Bin or its equivalent and tell whether it went."""
    from PySide6.QtCore import QFile

    return QFile(str(path)).moveToTrash()


class ReviewSession:
    """Limit interactive requests to current snapshots and explicit user imports."""

    def __init__(self, folder, tmp, base=None, switched=None):
        self.folder = folder
        self.viewed: Optional[str] = None  # A saved session opened to look at; None follows the agent's session.
        self.tmp = tmp
        self.base = Path(base or Path.cwd())
        self.switched = switched
        self.library = live_library.Library(self.base)
        self.listing = threading.Lock()
        self.meaning = Meaning(self.base)
        self.load = lru_cache(maxsize=6)(self._load)  # Compare mode shows up to four versions.
        self.listed: dict = {}  # The projects last shown, by folder and session.
        self.clips: OrderedDict = OrderedDict()  # Recent moving previews; each holds two short RGB clips.

    def _load(self, revision, path):
        clock = FrameIndex(path)
        return clock, _navigation(self.folder, path, clock)

    def _projects(self):
        with self.listing:  # A second reader waits for the pictures instead of making them again.
            return self._list_projects()

    def _list_projects(self):
        rows = live_projects.scan(self.base)
        current = str(self.folder)
        for row in rows:
            row["current"] = row["live"] == current and (
                row["active"] if self.viewed is None else row["session"] == self.viewed)
            row["thumb"] = self._thumb(row)
        if not any(r["current"] for r in rows):
            # The open folder has no finished version yet, or lies outside this workspace.
            name = live_projects.title(self.folder, self.viewed) or self.folder.parent.parent.name or str(self.folder)
            rows.insert(0, dict(name=name, live=current, root=str(self.folder.parent.parent), place=current, kind="live",
                                session=None, active=True, current=True, modified=0, size=0,
                                versions=len(session_files(self.folder, self.viewed)) if self.folder.is_dir() else 0,
                                to_check=0, waiting=0, agent=None, latest=None))
        self.listed = {(row["live"], row["session"]): row for row in rows}
        return dict(projects=rows, requirements=requirements())

    def _project_details(self, request) -> dict:
        """Tell where one listed edit stands: its last version and the answered notes, newest first."""
        row = self.listed[request["path"], request.get("session")]
        result: dict[str, Any] = dict(video=None, version=None, why=None, notes=[])
        if row["latest"]:
            try:
                from clipflow.picture.rendering.animation_video import probe_stream

                stream = probe_stream(Path(row["latest"]))
                top, bottom = map(int, stream["avg_frame_rate"].split("/"))
                result["video"] = dict(width=stream["width"], height=stream["height"], fps=top / bottom,
                                       seconds=float(stream["duration"]))
            except Exception:
                pass  # The rest is still worth showing.
        if row["session"]:
            folder = Path(row["live"])
            order = {key: index for index, key in enumerate(session_files(folder, row["session"]))}
            result.update(version=len(order) - 1 if order else None,
                          why=live_descriptions.read(Path(row["latest"])) if row["latest"] else None)
            result["notes"] = [dict(version=order[note["revision"]], frame=note["frame"], end_frame=note["end_frame"],
                                    text=note["text"], reply=note["reply"])
                               for note in reversed(live_feedback.notes(folder, session=row["session"]))
                               if note["status"] in ("addressed", "needs_review")][:3]
        return result

    def _thumb(self, row):
        """Cache one frame from the newest version. Failures just leave the card plain."""
        try:
            return str(thumbnail(Path(row["latest"]), self.tmp / "thumbs", width=448)) if row["latest"] else None
        except Exception:
            return None

    def _listed(self, request):
        """Find a listed project, so a request can never name another folder."""
        rows = [r for r in self._projects()["projects"] if r["live"] == request["path"]]
        key = request.get("session")
        row = next((r for r in rows if (r["session"] == key if key else r["active"])), None)
        if not row:
            raise ValueError("This project is no longer available.")
        return row

    def _card_image(self, item):
        """Return a small picture of one listed overlay or scene, or None."""
        try:
            path = Path(item["path"])
            if item["kind"] == "image":
                return str(path)
            if path.suffix.lower() in live_library.VIDEO and path.is_file():
                return str(thumbnail(path, self.tmp / "thumbs", width=128))
        except Exception:
            pass
        return None

    def title(self) -> str:
        """The name of the edit on screen."""
        return live_projects.title(self.folder, self.viewed) or self.folder.parent.parent.name

    def agent_elsewhere(self) -> Optional[Path]:
        """The Live folder whose current session the agent works in, when another edit is on screen."""
        if self.viewed is not None:
            return None if self.viewed == current_session(self.folder) else self.folder
        shared = self.base.resolve() / "output/live"
        seen = live_projects.agent_seen(shared) if shared != self.folder.resolve() else None
        return shared if seen and time.time() - seen < live_projects.AGENT_ACTIVE else None

    def _show(self, folder: Path, session: Optional[str]) -> dict:
        self.folder, self.viewed = folder, session
        self.load.cache_clear()
        if self.switched:
            self.switched(folder)
        return dict(session=str(folder / ".session.json"), name=self.title())

    def _switch(self, request):
        """Show another project. What the agent works in stays as it is. Only listed projects can be opened."""
        row = self._listed(request)
        folder = Path(row["live"])
        if row["kind"] == "previews":
            live_projects.seed(Path(row["root"]))
        return dict(self._show(folder, None if row["active"] else row["session"]), name=row["name"])

    def _resume(self, request):
        """Show a saved edit and send new versions to it, unless the agent is working in another edit there."""
        row = self._listed(request)
        folder = Path(row["live"])
        if not row["session"] or row["active"]:
            return dict(self._show(folder, None), name=row["name"])
        seen = live_projects.agent_seen(folder)
        if seen and time.time() - seen < live_projects.AGENT_ACTIVE:
            return dict(self._show(folder, row["session"]), name=row["name"], destination=False)
        live_projects.restore(folder, row["session"])
        return dict(self._show(folder, None), name=row["name"], destination=True)

    def _continue_here(self, request):
        """Send new versions to the edit on screen, even while the agent works in another one."""
        if self.viewed is not None and self.viewed != current_session(self.folder):
            live_projects.restore(self.folder, self.viewed)
        return dict(self._show(self.folder, None), destination=True)

    def _motion(self, category: str, key: str, shot: bool = False) -> dict:
        """Play an effect, transition or overlay on the built-in clip: plain and treated frames, kept for the last few."""
        if ("sample",) not in self.clips:
            self.clips[("sample",)] = library_previews.sample_source()
        frames, cut, fps = self.clips[("sample",)]
        item = self.library.find(category, key)
        cache_key: tuple = (category, key, shot)
        if category == "overlays":
            info = Path(item["path"]).stat()
            cache_key += (item["path"], info.st_mtime_ns, info.st_size)
        if cache_key not in self.clips:
            if category == "overlays":
                made = library_previews.overlay_motion(Path(item["path"]), frames)
            else:
                made = library_previews.motion(self.base, key, frames, cut, shot=shot)
            self.clips[cache_key] = made
            while len(self.clips) > 5:  # The sample and four effects, about 30 MB each.
                oldest = next(k for k in self.clips if k != ("sample",))
                self.clips.pop(oldest)
        self.clips.move_to_end(cache_key)
        plain, treated = self.clips[cache_key]
        return dict(key=key, fps=fps, plain=plain, treated=treated)

    def _library(self, request: dict) -> dict:
        """List one Library tab. A `meaning` request also puts the closest matches by meaning first."""
        category, query = request.get("category") or "effects", request.get("query") or ""
        group = request.get("group", "")
        if category == "media":
            return dict(self._media(query, group, request.get("revision")), category=category)
        for source in live_library.BROWSE.get(category, (category,)) if request.get("refresh") else ():
            if source != "transitions":  # Read together with the effects.
                self.library.listing(source, refresh=True)
        closest, note = (), ""
        if request.get("meaning") and query:
            try:
                closest = self.meaning.search(category, query)
                note = "" if closest or category != "audio" else "Search by meaning starts after the agent's first sound search."
            except Exception as error:  # The words still found something.
                note = f"Found by name only: {str(error)[:160] or type(error).__name__}"
        page = self.library.page(category, query, offset=int(request.get("offset", 0)), group=group, closest=closest)
        return dict(page, category=category, note=note)

    def _footage_item(self, item: dict) -> dict:
        """Prepare one listed shot or song for playing."""
        path = Path(item["path"])
        if item["kind"] == "music":
            return dict(item, image=str(library_previews.waveform(path, self.tmp / "library")), play="audio", media=str(path))
        image = self.execute(dict(action="shot_image", path=item["path"], start=item["start"], end=item["end"]))
        return dict(item, image=image, play="video", media=str(path),
                    span=(item["start"], item["end"]) if item["end"] else None)

    def _media(self, query: str, group: str, revision: Optional[str]) -> dict:
        """List the shots and songs the edit on screen works with."""
        version = session_files(self.folder, self.viewed).get(revision or "") if self.folder.is_dir() else None
        rows = footage(self.base, self.folder, self.viewed, version)
        groups = list(dict.fromkeys(row["group"] for row in rows))
        words = query.casefold().split()
        shown = [row for row in rows if (not group or row["group"] == group)
                 and all(word in f"{row['title']} {row['meta']}".casefold() for word in words)]
        empty = ("" if shown else f"Nothing matches '{query}'." if words else "Nothing here. Try All." if group
                 else "No videos known for this edit yet.")
        return dict(items=shown, total=len(shown), groups=groups, empty=empty, offset=0, limit=max(1, len(shown)))

    def _settings(self):
        rows = settings.describe()
        size, rate = self._newest()[:2] if self._has_versions() else (None, None)
        rows += [edit_format.setting(edit_format.chosen(self.folder, self.viewed), size),
                 edit_format.rate_setting(edit_format.chosen_rate(self.folder, self.viewed), rate)]
        return dict(settings=rows, features=settings.features(rows), agent=settings.agent_status(),
                    claude=settings.claude_status(),
                    keys=api_keys.describe(), key_store=api_keys.store_name(), memory=taste.describe(),
                    file=str(settings_file()), requirements=requirements())

    def _library_item(self, request):
        if request["category"] == "footage":
            return self._footage_item(request["item"])
        return library_previews.preview(self.library, request["category"], request["key"], self.tmp / "library")

    def _shot_image(self, request):
        at = request["start"] + (request["end"] - request["start"]) / 2 if request.get("end") else None
        return str(thumbnail(Path(request["path"]), self.tmp / "thumbs", width=320, at=at))

    def _api_key(self, request):
        """Save a key, or remove it when no value is given."""
        if request.get("value"):
            api_keys.save(request["key"], request["value"])
            return dict(self._settings(), saved_key=request["key"])
        api_keys.remove(request["key"])
        return dict(self._settings(), removed_key=request["key"])

    def _setting(self, request):
        if (key := request["key"]) in ("size", "fps"):
            read = edit_format.parse if key == "size" else edit_format.parse_rate
            changed = self._format({key: read(request["value"]) if request.get("value") else None})
            return dict(self._settings(), saved=key, format=changed)
        settings.save(request["key"], request.get("value") or "")
        return dict(self._settings(), saved=request["key"])

    def _open(self, request):
        path = open_video(Path(request["path"]), request.get("folder") or self.folder)
        self.viewed = None  # The opened video starts the agent's next session.
        return dict(opened=path.name)

    def _rename_project(self, request):
        row = self._listed(request)
        name = " ".join(str(request["name"]).split())[:70]
        if not name:
            raise ValueError("Give the project a name.")
        live_projects.change(Path(row["live"]), row["session"], title=name)
        return self._projects()

    def _project_files(self, request):
        """Preview the exact version paths and optionally check for additional folders."""
        return self._deletion_plan(self._listed(request), request.get("files", False))

    def _deletion_plan(self, row: dict, files: bool) -> dict:
        folder = Path(row["live"])
        _, videos, metadata = live_projects.deletion_files(folder, row["session"])
        found = working_files(folder, row["session"], self.base, list(self.listed.values())) if files else None
        return dict(videos=list(map(str, videos.values())), metadata=list(map(str, metadata)),
                    size=sum(path.stat().st_size for path in [*videos.values(), *metadata]),
                    folders=sorted(map(str, found["paths"])) if found else [],
                    extra=found["size"] if found else 0, whole=found["whole"] if found else None)

    def _delete_project(self, request):
        """Delete a listed edit that is neither on screen nor in an agent's work, on request with its working files."""
        row = self._listed(request)
        if row["current"] or not row["session"]:
            raise ValueError("Open another project before deleting this one.")
        if row["agent"] and time.time() - row["agent"] < live_projects.AGENT_ACTIVE:
            raise ValueError("The agent is working on this project.")
        folder = Path(row["live"])
        plan = self._deletion_plan(row, request.get("files", False))
        if request.get("expected", plan) != plan:
            raise ValueError("Project files or folders changed. Review them again before deleting.")
        folders = [Path(path) for path in plan["folders"]]
        if plan["whole"]:
            if not _trash(*folders):
                raise OSError("Nothing was deleted. The system trash did not take the folder.")
        else:
            live_projects.delete(folder, row["session"], _trash, folders, plan)
        return self._projects()

    def _has_versions(self) -> bool:
        return self.folder.is_dir() and bool(session_files(self.folder, self.viewed))

    def _newest(self):
        """Return the size, whole frame rate and navigation of the newest version."""
        revision, path = next(reversed(session_files(self.folder, self.viewed).items()))
        clock, info = self.load(revision, path)
        return clock.size, round(clock.fps), info

    def _wanted(self) -> dict:
        """The picked size and frame rate, each None once the newest version has it."""
        size = edit_format.chosen(self.folder, self.viewed)
        rate = edit_format.chosen_rate(self.folder, self.viewed)
        if (size or rate) and self._has_versions():
            now = self._newest()
            size, rate = size if size != now[0] else None, rate if rate != now[1] else None
        return dict(size=size, fps=rate)

    def _format(self, request):
        """Keep the picked size or rate with the edit, or drop it for None; the agent's next render reads it."""
        reframe = False
        if "fps" in request:
            edit_format.choose_rate(self.folder, request["fps"], self.viewed)
        elif request["size"] is None:
            edit_format.clear(self.folder, self.viewed)
        elif self._has_versions():
            now, _, info = self._newest()
            reframe = edit_format.choose(self.folder, tuple(request["size"]), now, self.viewed, info)
        else:
            edit_format.record(self.folder, tuple(request["size"]))
        seen = live_projects.agent_seen(self.folder)
        return dict(wanted=self._wanted(), reframe=reframe,
                    working=bool(seen and time.time() - seen < live_projects.AGENT_ACTIVE))

    def _add_note(self, request, clock, info):
        """Save a note on one frame or a range, with an optional drawing."""
        start, end = request["frame"], request.get("end", request["frame"])
        sketch = request.get("sketch")
        if sketch:
            if not 0 <= sketch["frame"] < len(clock.pts):
                raise ValueError("Frame outside this cut.")
            sketch = dict(sketch, seconds=clock.times[sketch["frame"]])
        live_feedback.add(self.folder, request["revision"], request["text"], start, end,
                          clock.times[start], clock.times[end], info, session=self.viewed, sketch=sketch)

    def _review(self, request):
        """Load a version, show one frame of it, or read and change its notes."""
        action, revision = request["action"], request["revision"]
        path = session_files(self.folder, self.viewed).get(revision)
        if not path:
            raise ValueError("This revision is no longer active.")
        clock, info = self.load(revision, path)
        if action in ("frame", "add"):
            start = request["frame"]
            if not 0 <= start <= request.get("end", start) < len(clock.pts):
                raise ValueError("Frame outside this cut.")
        if action == "frame":
            clock.image(start, self.tmp / f"{request['seq']}.png")
            return dict(frame=start)
        if action == "add":
            self._add_note(request, clock, info)
        elif action == "decision":
            live_feedback.update(self.folder, request["id"], request["version"], request["status"], user=True,
                                 session=self.viewed)
        elif action not in ("load", "notes"):
            raise ValueError("Unknown review command.")
        result = dict(notes=live_feedback.notes(self.folder, info=info, session=self.viewed))
        if action == "load":
            result.update(clock.metadata(), cuts=info.get("cuts", []), cuts_known=bool(info),
                          size=clock.size, wanted=self._wanted())
        return result

    # What the window can ask for. Everything else concerns the version on screen; see `_review`.
    _ACTIONS = {
        "library": _library,
        "library_card": lambda self, request: self._card_image(request["item"]),
        "library_warm": lambda self, request: self.library.warm(),
        "library_stamp": lambda self, request: self.library.visual_stamp(request.get("category")),
        "library_motion": lambda self, request: self._motion(
            request.get("category") or "effects", request["key"], bool(request.get("shot"))),
        "library_item": _library_item,
        "shot_image": _shot_image,
        "settings": lambda self, request: self._settings(),
        "setting": _setting,
        "memory_file": lambda self, request: dict(path=taste.open_file()),
        "api_key": _api_key,
        "remove_model": lambda self, request: dict(
            removed_model=removal.remove(request["model"]), model=request["model"], **self._settings()),
        "move_agent_values": lambda self, request: dict(self._settings(), moved=settings.move_agent_values()),
        "format": _format,
        "open": _open,
        "projects": lambda self, request: self._projects(),
        "project_details": _project_details,
        "rename_project": _rename_project,
        "delete_project": _delete_project,
        "project_files": _project_files,
        "switch": _switch,
        "resume": _resume,
        "continue_here": _continue_here,
        "follow_agent": lambda self, request: self._show(self.agent_elsewhere() or self.folder, None),
    }

    def execute(self, request):
        """Run one request of the player window."""
        return self._ACTIONS.get(request["action"], ReviewSession._review)(self, request)
