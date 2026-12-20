"""Serve local versioned MP4 previews and publish finished renders atomically."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from clipflow.application import live_activity, live_projects
from clipflow.application.live_media import publish, revisions
from clipflow.application.live_media import session_files as _session_files
from clipflow.infrastructure import live_windows
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.interfaces.commands.live_review import ReviewSession, describe, open_video, requirements


def _bounds(header: str, size: int) -> tuple[int, int]:
    """Convert one HTTP byte range to a half-open interval."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError
    left, right = match.groups()
    start = int(left) if left else max(0, size - int(right))
    end = min(size, int(right) + 1) if left and right else size
    if start >= end:
        raise ValueError
    return start, end


class Player(ThreadingHTTPServer):
    """Bind a single preview directory to the loopback interface."""

    def __init__(self, folder: Path, port: int):
        self.folder = folder.resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.html = Path(__file__).with_name("live.html").read_bytes()
        super().__init__(("127.0.0.1", port), _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: Player

    def log_message(self, format, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        try:
            if self.path == "/":
                return self._data("text/html; charset=utf-8", self.server.html)
            files = revisions(self.server.folder)
            if self.path == "/versions":
                items = [{"url": url, "name": path.stem} for url, path in files.items()]
                return self._data("application/json", json.dumps(items).encode())
            if self.path not in files:
                return self.send_error(404)
            with files[self.path].open("rb") as stream:
                self._video(stream)
        except (ConnectionError, TimeoutError):
            pass
        except OSError:
            self.send_error(404)

    def _data(self, mime: str, data: bytes):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data)

    def _video(self, stream):
        size = os.fstat(stream.fileno()).st_size
        header = self.headers.get("Range")
        try:
            start, end = _bounds(header, size) if header else (0, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(206 if header else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start))
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        stream.seek(start)
        remaining = end - start
        while remaining:
            data = stream.read(min(remaining, 256 * 1024))
            if not data:
                break
            self.wfile.write(data)
            remaining -= len(data)


def _write_playlist(path: Path, files: dict[str, Path]) -> None:
    """Hand a complete list to the desktop reader without exposing partial JSON."""
    entries = [
        {
            "id": key,
            "path": str(file),
            "name": re.sub(r"-tmp[\w-]{8}$", "", file.stem),
            "marker": str(file.parent / f".agent-{live_activity.revision_key(file)}.json"),
        }
        for key, file in files.items()
    ]
    write_json_atomic(path, entries)


def _desktop(folder: Path) -> int:
    """Follow local revisions until the Windows player closes. The window may switch projects."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = Path(__file__).with_name("live.ps1")
    with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp, live_windows.wake_event() as (wake, signal):
        playlist = Path(tmp) / "versions.json"
        _write_playlist(playlist, {})
        print(f"ClipFlow  |  Watching {folder}", flush=True)
        command = [str(shell), "-NoProfile", "-NonInteractive", "-STA", "-File", str(script), str(playlist)]
        command.append(str(folder / ".session.json"))

        def switched(target):
            _write_playlist(playlist, _session_files(target))
            signal()

        session = ReviewSession(folder, Path(tmp), base=Path.cwd(), switched=switched)
        with subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.PIPE) as window:
            try:
                # The window installs its message hook before announcing its handle.
                hwnd = int(window.stdout.readline() or 0)
                worker = threading.Thread(target=session.serve, args=(window.stdout,), daemon=True)
                worker.start()
                files = None
                while hwnd:
                    current = session.folder
                    # Arm notifications before reading, so no change between the two is lost.
                    with live_windows.changes(current, wake) as changed, live_windows.listener(current):
                        while hwnd and session.folder == current:
                            latest = _session_files(current)
                            if files is None or list(latest) != list(files):
                                _write_playlist(playlist, latest)
                                files = latest
                            live_windows.notify(hwnd, window.pid)
                            if not changed(window):
                                hwnd = 0
                    files = None
                window.wait()
                worker.join()
                if window.returncode:
                    print("Windows playback unavailable. Try clipflow live --browser.", file=sys.stderr)
                return window.returncode
            finally:
                if window.poll() is None:
                    window.terminate()


def handle_live(args: argparse.Namespace) -> int:
    """Open a local player or publish a finished revision without starting a server."""
    if getattr(args, "check", False):
        rows = requirements()
        print("ClipFlow player requirements\n" + describe(rows))
        return 1 if any(r["required"] and not r["ok"] for r in rows) else 0
    try:
        if args.project is not None:
            if args.folder != Path("output/live"):
                raise ValueError("Use --project or --folder, not both.")
            root = args.project
            if not root.is_dir() and (Path("output") / root).is_dir():
                root = Path("output") / root
            if not root.is_dir() and not (args.video or args.begin):
                raise ValueError("Choose an existing project directory or start with a video.")
            args.folder = root / "output/live"
            if not (args.video or args.begin):
                live_projects.seed(root)
        if args.video:
            if args.publish or args.begin or args.status or args.at is not None:
                raise ValueError("Open a video separately from publication and session commands.")
            print(open_video(args.video, args.folder))
        if args.begin is not None or args.status is not None:
            args.folder.mkdir(parents=True, exist_ok=True)
            path = args.folder / ".session.json"
            if args.begin is not None:
                live_projects.archive(args.folder)
                session = dict(
                    title=args.begin[:70], previous=list(revisions(args.folder)), started=time.time()
                )
            else:
                session = (
                    json.loads(path.read_text(encoding="utf8"))
                    if path.is_file()
                    else dict(title="Live", previous=[])
                )
            session.update(message=(args.status or "Preparing footage")[:240], updated=time.time())
            write_json_atomic(path, session)
            if args.begin is None and args.publish is None and args.at is None:
                return 0
        if args.at is None and (args.point or args.note):
            raise ValueError("Use --at with --point or --note.")
        if args.at is not None:
            if args.publish is not None:
                raise ValueError("Publish the preview first, then use --at.")
            files = _session_files(args.folder)
            if not files:
                raise ValueError("Publish an MP4 first.")
            video = next(reversed(files.values()))
            live_activity.mark(
                args.folder, live_activity.revision_key(video), args.at, "edit", args.note or "", args.point
            )
            print(video)
            return 0
        if args.publish is not None:
            print(publish(args.publish, args.folder))
            return 0
        if not args.browser and not args.no_open and (getattr(args, "qt", False) or sys.platform != "win32"):
            try:
                from clipflow.interfaces.commands import live_qt
            except ImportError:
                if getattr(args, "qt", False):
                    raise ValueError("The cross-platform player needs PySide6: uv sync --extra player") from None
            else:
                return live_qt.run(args.folder, base=Path.cwd())
        if sys.platform == "win32" and not args.browser and not args.no_open:
            rows = requirements()
            if any(r["required"] and not r["ok"] for r in rows):
                print("ClipFlow cannot open the player:\n" + describe(rows), file=sys.stderr)
                return 1
            if not all(r["ok"] for r in rows):
                print(describe([r for r in rows if not r["ok"]]), flush=True)
            return _desktop(args.folder)
        with Player(args.folder, args.port) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"ClipFlow  {url}\nWatching {server.folder}\nCtrl+C to stop.", flush=True)
            if not args.no_open:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, OverflowError) as exc:
        print(f"ClipFlow failed: {exc}", file=sys.stderr)
        return 1
    return 0
