"""Resolve explicitly configured graphics executables."""

import os
from pathlib import Path


def _configured_file(name: str) -> Path:
    """Resolve an absolute local file configured by the server."""
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Missing configuration: {name}")

    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    if not path.is_file():
        raise FileNotFoundError(f"Configured file not found: {name}")

    return path.resolve(strict=True)


def hyperframes_paths() -> tuple[Path, Path]:
    """Resolve the configured Node.js and HyperFrames CLI files."""
    node = _configured_file("CLIPFLOW_NODE_EXE")
    cli = _configured_file("CLIPFLOW_HYPERFRAMES_CLI")
    if cli.suffix.lower() not in {".js", ".mjs", ".cjs"}:
        raise ValueError("Expected a HyperFrames CLI script")
    return node, cli
