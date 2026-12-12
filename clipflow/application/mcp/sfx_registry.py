"""Compose configured sound libraries for a single MCP request."""

import json
import os
import re
from importlib import metadata
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace
from clipflow.effects.adapters.openverse import OpenverseSFX
from clipflow.effects.library import search_sfx


class Settings(BaseModel):
    """An explicitly configured sound library."""

    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    folders: Optional[list[str]] = Field(default=None, min_length=1)
    plugin: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")
    api_key_env: Optional[str] = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    require_confirmation: bool = True


def _settings() -> dict[str, Settings]:
    """Read only the file selected by the server operator."""
    sources = {"local": Settings(enabled=True), "openverse": Settings(enabled=True)}
    filename = os.environ.get("CLIPFLOW_SFX_CONFIG")
    if filename is None:
        return sources
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    try:
        path = Path(filename)
        if not path.is_absolute():
            raise ValueError
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"sfx"} or not isinstance(data["sfx"], dict):
            raise ValueError
        for name, values in data["sfx"].items():
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) or not isinstance(values, dict):
                raise ValueError
            if name in sources:
                if set(values) - ({"enabled", "folders"} if name == "local" else {"enabled"}):
                    raise ValueError
                values.setdefault("enabled", True)
            elif "folders" in values or "plugin" not in values:
                raise ValueError
            sources[name] = Settings.model_validate(values)
    except (OSError, ValueError):
        raise ValueError("Invalid CLIPFLOW_SFX_CONFIG. Check the absolute path and [sfx] tables.") from None
    return {name: settings for name, settings in sources.items() if settings.enabled}


def _resolve(settings: Settings) -> tuple[str, Optional[metadata.EntryPoint]]:
    """Inspect registration without importing plugin code."""
    if not settings.plugin:
        return "ready", None
    matches = list(metadata.entry_points(group="clipflow.sfx", name=settings.plugin))
    if len(matches) != 1:
        return ("ambiguous" if matches else "not_installed"), None
    if settings.api_key_env and not os.environ.get(settings.api_key_env):
        return "missing_key", None
    return "ready", matches[0]


class PluginSFX:
    """Load a selected package only after query validation and client approval."""

    def __init__(self, name: str, settings: Settings, entry: metadata.EntryPoint):
        self.name = name
        self.settings = settings
        self.entry = entry

    def search(self, query: str, page: int, limit: int) -> tuple[list[dict], bool]:
        """Return a bounded page without forwarding provider exceptions or keys."""
        env = self.settings.api_key_env
        key = os.environ.get(env) if env else None
        if env and not key:
            raise ValueError("Missing SFX provider key")
        try:
            factory = self.entry.load()
            provider = factory(api_key=key) if env else factory()
            rows, more = provider.search(query, page, limit)
            if not isinstance(rows, list) or len(rows) > limit or not isinstance(more, bool):
                raise ValueError
            if any(not isinstance(row, dict) or not isinstance(row.get("title"), str) for row in rows):
                raise ValueError
            results = [dict(row, provider=self.name) for row in rows]
            payload = json.dumps(results, ensure_ascii=False, allow_nan=False)
            if len(payload.encode()) > 128_000 or (key and json.dumps(key, ensure_ascii=False)[1:-1] in payload):
                raise ValueError
            return results, more
        except Exception:
            raise RuntimeError(f"SFX plugin failed or returned invalid metadata: {self.name}") from None


class SFXRegistry:
    """Use the same configuration for selection, confirmation and search."""

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.sources = _settings()
        self._entries = {}

    def _entry(self, name: str) -> tuple[str, Optional[metadata.EntryPoint]]:
        if name not in self._entries:
            self._entries[name] = _resolve(self.select(name))
        return self._entries[name]

    def describe(self) -> dict:
        """List enabled sources without exposing paths, credentials or plugin code."""
        return {"providers": [
            {"name": name, "status": self._entry(name)[0],
             "require_confirmation": bool(cfg.plugin and cfg.require_confirmation)}
            for name, cfg in self.sources.items()
        ]}

    def needs_confirmation(self, name: str) -> bool:
        """Check availability before asking for confirmation."""
        status, _ = self._entry(name)
        if status != "ready":
            raise ValueError(f"SFX plugin unavailable: {status}")
        cfg = self.sources[name]
        return bool(cfg.plugin and cfg.require_confirmation)

    def select(self, name: str) -> Settings:
        """Reject disabled and unconfigured sources, including on legacy tools."""
        if name not in self.sources:
            raise ValueError("Unknown or disabled SFX provider")
        return self.sources[name]

    def search(
        self, name: str, query: str, page: int, limit: int, *,
        folders: Optional[list[str]] = None, confirmed: bool = False,
    ) -> dict:
        """Search one named source without fallback or automatic downloads."""
        cfg = self.select(name)
        if name == "local":
            roots = (cfg.folders or ["sfxs"]) if folders is None else folders
            return search_sfx(LocalSFX(self.workspace, roots), query, page, limit)
        if name == "openverse":
            return search_sfx(OpenverseSFX(), query, page, limit)
        if not 1 <= len(query.strip()) <= 200:
            raise ValueError("Use a search phrase of 1 to 200 characters")
        if cfg.require_confirmation and not confirmed:
            raise ValueError("SFX plugin requires confirmation")
        status, entry = self._entry(name)
        if entry is None:
            raise ValueError(f"SFX plugin unavailable: {status}")
        return search_sfx(PluginSFX(name, cfg, entry), query, page, limit)
