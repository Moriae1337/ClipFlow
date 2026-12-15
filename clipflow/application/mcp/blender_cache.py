"""Keep a bounded index of explicitly reusable Blender results per MCP server."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import Lock

from clipflow.application.mcp.graphics_sources import _sha256
from clipflow.application.mcp.workspace import Workspace


class BlenderRenderCache:
    """Verify cached file contents without retaining images or media in memory."""

    def __init__(self):
        self._entries = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def key(ws: Workspace, executable: Path, scene: str, fingerprint: str) -> tuple:
        info = executable.stat()
        return (ws.root, scene, fingerprint, executable, info.st_size, info.st_mtime_ns)

    def lookup(self, ws: Workspace, key: tuple) -> dict:
        """Return an independent response only while every recorded dependency still matches."""
        with self._lock:
            entry = self._entries.get(key)
        if not entry:
            return {}
        result, files, external = entry
        try:
            for path, expected in files.items():
                if ws.contained(path) != path or not path.is_file() or _sha256(path) != expected:
                    return {}
            for path, stamp in external.items():
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != stamp:
                    return {}
        except (ValueError, OSError):
            return {}
        with self._lock:
            if self._entries.get(key) is entry:
                self._entries.move_to_end(key)
        return dict(deepcopy(result), cache_hit=True)

    def remember(self, ws: Workspace, key: tuple, result: dict, external=()) -> None:
        """Record verified published files, leaving revisions on disk after eviction."""
        if "images" in result:
            paths = [ws.root / name for name in result["images"]]
            if "blend" in result:
                paths.append(ws.root / result["blend"])
        else:
            root = (ws.root / result["media"]).parent
            paths = [p for p in root.rglob("*") if p.is_file()]
        try:
            files = {p: _sha256(p) for p in paths if ws.contained(p) == p}
            if len(files) != len(paths) or not files:
                return
            stamps = {}
            for path in external:
                stat = path.stat()
                stamps[path] = stat.st_size, stat.st_mtime_ns
        except (ValueError, OSError):
            return
        with self._lock:
            self._entries[key] = (deepcopy(result), files, stamps)
            self._entries.move_to_end(key)
            if len(self._entries) > 32:
                self._entries.popitem(last=False)
