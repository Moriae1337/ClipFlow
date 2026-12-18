"""Serve local versioned MP4 previews and publish finished renders atomically."""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from clipflow.application import live_activity
from clipflow.infrastructure.json_io import write_json_atomic


@lru_cache(maxsize=256)
def _complete(path: Path, size: int, modified: int) -> bool:
    """Check top-level MP4 box boundaries without reading the video payload."""
    boxes = set()
    with path.open("rb") as f:
        while f.tell() < size:
            offset = f.tell()
            header = f.read(8)
            if len(header) != 8:
                return False
            length, kind = struct.unpack(">I4s", header)
            if length == 1:
                length = int.from_bytes(f.read(8), "big")
            if length == 0:
                length = size - offset
            if length < f.tell() - offset or offset + length > size:
                return False
            boxes.add(kind)
            f.seek(offset + length)
    return {b"ftyp", b"moov", b"mdat"} <= boxes


def publish(source: Path, folder: Path) -> Path:
    """Snapshot one finished render under a unique name in the watched directory."""
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError("Choose a finished MP4 file.")
    before = source.stat()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as temp:
        staging = Path(temp.name)
    try:
        shutil.copyfile(source, staging)
        info = staging.stat()
        if source.stat().st_mtime_ns != before.st_mtime_ns or info.st_size != before.st_size:
            raise ValueError("The source changed during publication.")
        if not _complete(staging, info.st_size, info.st_mtime_ns):
            raise ValueError("Incomplete MP4 container.")
        final = folder / f"{source.stem}-{staging.stem}.mp4"
        staging.rename(final)
        live_activity.link_snapshot(source, final)
        return final
    finally:
        staging.unlink(missing_ok=True)


def revisions(folder: Path) -> dict[str, Path]:
    """Return immutable media URLs in publication order, skipping incomplete writes."""
    files = []
    for path in folder.iterdir():
        if path.suffix.lower() != ".mp4" or path.name.startswith("."):
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if not _complete(path, info.st_size, info.st_mtime_ns):
                continue
        except OSError:
            continue
        identity = f"{path.name}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
        url = "/media/" + hashlib.sha256(os.fsencode(identity)).hexdigest()
        files.append((info.st_mtime_ns, path.name, url, path))
    return {url: path for _, _, url, path in sorted(files)}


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
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(entries), encoding="utf-8")
    staging.replace(path)


def _session_files(folder: Path) -> dict[str, Path]:
    """Hide earlier projects from a new session without deleting any media."""
    session = folder / ".session.json"
    previous = set()
    if session.is_file():
        previous.update(json.loads(session.read_text(encoding="utf8"))["previous"])
    return {key: path for key, path in revisions(folder).items() if key not in previous}


def _desktop(folder: Path) -> int:
    """Follow local revisions until the Windows player closes."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = Path(__file__).with_name("live.ps1")
    with tempfile.TemporaryDirectory(prefix="clipflow-live-") as tmp:
        playlist = Path(tmp) / "versions.json"
        files = _session_files(folder)
        _write_playlist(playlist, files)
        print(f"ClipFlow Live  |  Watching {folder}", flush=True)
        command = [str(shell), "-NoProfile", "-NonInteractive", "-STA", "-File", str(script), str(playlist)]
        command.append(str(folder / ".session.json"))
        with subprocess.Popen(command, creationflags=subprocess.CREATE_NO_WINDOW) as window:
            try:
                while window.poll() is None:
                    try:
                        window.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        current = _session_files(folder)
                        if list(current) != list(files):
                            try:
                                _write_playlist(playlist, current)
                            except PermissionError:
                                # Windows may still be closing a short-lived reader.
                                continue
                            files = current
                if window.returncode:
                    print("Windows playback unavailable. Try clipflow live --browser.", file=sys.stderr)
                return window.returncode
            finally:
                if window.poll() is None:
                    window.terminate()


def handle_live(args: argparse.Namespace) -> int:
    """Open a local player or publish a finished revision without starting a server."""
    try:
        if args.begin is not None or args.status is not None:
            args.folder.mkdir(parents=True, exist_ok=True)
            path = args.folder / ".session.json"
            if args.begin is not None:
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
        if sys.platform == "win32" and not args.browser and not args.no_open:
            return _desktop(args.folder)
        with Player(args.folder, args.port) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(f"ClipFlow Live  {url}\nWatching {server.folder}\nCtrl+C to stop.", flush=True)
            if not args.no_open:
                webbrowser.open(url)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, OverflowError) as exc:
        print(f"ClipFlow Live failed: {exc}", file=sys.stderr)
        return 1
    return 0
