"""Send authenticated local import requests to the open CEP panel."""

import json
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


class AfterEffectsBridge:
    """Keep import receipts tied to one panel session to prevent duplicate edits."""

    def __init__(self, discovery_path=None):
        self.discovery_path = (
            Path(discovery_path)
            if discovery_path
            else Path(tempfile.gettempdir()) / "clipflow-ae-bridge.json"
        )
        self._sessions = {}
        self._http = build_opener(ProxyHandler({}))

    def import_plan(self, plan: Path, request_id: str) -> dict:
        """Submit once or read its receipt; a pending import must be polled with the same ID."""
        try:
            endpoint = json.loads(self.discovery_path.read_text(encoding="utf-8"))
            port, token = endpoint["port"], endpoint["token"]
            if type(port) is not int or not 1 <= port <= 65535 or not isinstance(token, str) or not token:
                raise ValueError("Invalid bridge endpoint")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError("Open the ClipFlow panel in After Effects to enable MCP import") from error
        session = (port, token)
        previously_submitted = request_id in self._sessions
        if request_id in self._sessions and self._sessions[request_id] != session:
            raise RuntimeError(
                "After Effects panel session changed; inspect AE before starting another import"
            )
        self._sessions[request_id] = session
        payload = json.dumps({"request_id": request_id, "plan_path": str(plan)}, ensure_ascii=True).encode(
            "utf-8"
        )
        request = Request(
            f"http://127.0.0.1:{port}/imports",
            data=payload,
            method="POST",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        try:
            with self._http.open(request, timeout=3) as response:
                result = json.loads(response.read(16384))
            if result.get("request_id") != request_id or result.get("state") not in {
                "pending",
                "completed",
                "failed",
            }:
                raise ValueError("Invalid import receipt")
            return result
        except HTTPError as error:
            if not previously_submitted and error.code in {400, 403, 404, 409, 413}:
                self._sessions.pop(request_id, None)
            try:
                message = json.loads(error.read(16384))["error"]
            except (ValueError, KeyError, TypeError):
                message = f"Bridge HTTP error {error.code}"
            raise RuntimeError(message) from error
        except (URLError, OSError, ValueError) as error:
            raise RuntimeError(
                "Cannot confirm AE import. Open the ClipFlow panel and retry the same job; do not manually duplicate it"
            ) from error
