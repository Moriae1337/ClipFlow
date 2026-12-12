"""Serve the After Effects panel's job view and corrections over authenticated loopback HTTP."""

import json
import os
import re
import secrets
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY = 16384
_JOB = re.compile(r"^/jobs/([0-9a-f]{32})(/revisions)?$")


def route(jobs, method: str, path: str, body: dict) -> tuple:
    """Map one panel request to a public ``EditJobs`` call; return an HTTP code and JSON body."""
    found = _JOB.match(path)
    try:
        if method == "GET" and path == "/jobs":
            return 200, {"jobs": jobs.list_jobs()}
        if found and method == "GET" and not found.group(2):
            return 200, jobs.status(found.group(1))
        if found and method == "POST" and found.group(2):
            return 200, jobs.revise_chapter(
                found.group(1), body.get("chapter"), note=body.get("note", ""),
                pace=body.get("pace"), restore_version=body.get("restore_version"),
            )
    except ValueError as error:
        return 400, {"error": str(error)}
    except RuntimeError as error:
        return 409, {"error": str(error)}
    return 404, {"error": "Unknown panel operation"}


class PanelControlServer:
    """Run ``route`` on 127.0.0.1 with a random token published in a discovery file."""

    def __init__(self, jobs, discovery_path=None):
        self.discovery = Path(discovery_path or Path(tempfile.gettempdir()) / "clipflow-panel-api.json")
        self.token = secrets.token_hex(32)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self, method):
                # A browser page sends Origin; the panel's Node client does not.
                if self.headers.get("Origin") or self.headers.get("Authorization") != f"Bearer {server.token}":
                    return self._reply(403, {"error": "Unauthorized panel request"})
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    return self._reply(413, {"error": "Request too large"})
                try:
                    body = json.loads(self.rfile.read(length) or b"{}") if method == "POST" else {}
                except ValueError:
                    return self._reply(400, {"error": "Body must be JSON"})
                self._reply(*route(jobs, method, self.path, body if isinstance(body, dict) else {}))

            def _reply(self, code, value):
                data = json.dumps(value, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._answer("GET")

            def do_POST(self):
                self._answer("POST")

            def log_message(self, *args):
                pass  # stdout belongs to the MCP stdio transport

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self):
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        temporary = self.discovery.with_suffix(f".{self.token[:8]}.tmp")
        temporary.write_text(json.dumps({"port": self._http.server_address[1], "token": self.token}))
        os.replace(temporary, self.discovery)
        return self

    def __exit__(self, *exc):
        self._http.shutdown()
        self._http.server_close()
        try:
            if json.loads(self.discovery.read_text())["token"] == self.token:
                self.discovery.unlink()
        except (OSError, ValueError, KeyError):
            pass
