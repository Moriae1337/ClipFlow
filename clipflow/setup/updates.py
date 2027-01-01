"""Discover stable ClipFlow releases and verify platform packages before handoff."""

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import BinaryIO, Callable
from urllib.request import Request, urlopen
from uuid import uuid4

from clipflow import __version__
from clipflow.core.files import publish_new
from clipflow.core.processes import popen

REPOSITORY = "Moriae1337/ClipFlow"
LATEST = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
RELEASES = f"https://github.com/{REPOSITORY}/releases"
PACKAGES = {
    "win32": "ClipFlow-{}-windows-x64-setup.exe",
    "darwin": "ClipFlow-{}-macos-arm64.dmg",
    "linux": "ClipFlow-{}-linux-x86_64.tar.xz",
    "deb": "clipflow_{}_amd64.deb",
}


@dataclass(frozen=True)
class Release:
    """A full installer from a stable, versioned GitHub release."""

    version: str
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        """Address of the installer, built here instead of taken from the release."""
        return f"{RELEASES}/download/v{self.version}/{self.name}"


def _version(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"[0-9]{1,9}\.[0-9]{1,9}\.[0-9]{1,9}", value):
        raise ValueError("Expected a stable ClipFlow version.")
    return tuple(map(int, value.split(".")))


def latest(platform: str, current: str = __version__) -> Release | None:
    """Find a newer stable release without trusting addresses or paths the release provides.

    Args:
        platform: Key of `PACKAGES`.
        current: Installed version.

    Returns:
        The release, or `None` when there is no newer one.

    Raises:
        OSError: GitHub could not be reached.
        ValueError: The release has no valid installer for this platform.
    """
    request = Request(LATEST, headers={"Accept": "application/vnd.github+json", "User-Agent": "ClipFlow"})
    with urlopen(request, timeout=10) as response:
        data = json.loads(response.read(2_000_000))
    if data.get("draft") or data.get("prerelease"):
        return None
    tag = data["tag_name"]
    if not tag.startswith("v"):
        raise ValueError("Unexpected ClipFlow release tag.")
    version = tag[1:]
    if _version(version) <= _version(current):
        return None
    name = PACKAGES[platform].format(version)
    for asset in data["assets"]:
        if asset["name"] != name or asset["state"] != "uploaded":
            continue
        digest = asset.get("digest") or ""
        size = asset["size"]
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or not 0 < size <= 2**31:
            raise ValueError("Missing or invalid installer checksum or size.")
        return Release(version, name, size, digest[7:])
    raise ValueError("No matching installer is available yet.")


def _transfer(source: BinaryIO, release: Release, stop: Event, progress: Callable[[int], None],
              output: BinaryIO | None = None) -> None:
    """Check a package against its release, copying it to `output` when given.

    Args:
        source: Open package.
        release: Expected size and hash.
        stop: Cancels the transfer when set.
        progress: Gets the percentage after each chunk.
        output: File that receives the bytes.

    Raises:
        InterruptedError: The transfer was cancelled.
        ValueError: Size or hash does not match.
    """
    digest = hashlib.sha256()
    count = 0
    while not stop.is_set():
        chunk = source.read(1024 * 1024)
        if not chunk:
            if count == release.size and digest.hexdigest() == release.sha256:
                return
            break
        count += len(chunk)
        if count > release.size:
            break
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
        progress(count * 100 // release.size)
    if stop.is_set():
        raise InterruptedError("Download cancelled.")
    raise ValueError("Installer verification failed. Please try again.")


def download(release: Release, folder: Path, stop: Event, progress: Callable[[int], None]) -> Path:
    """Download a package into a fresh folder and publish it only when verified.

    Args:
        release: Package to download.
        folder: Parent of the fresh folder; earlier downloads in it are kept.
        stop: Cancels the download when set.
        progress: Gets the percentage after each chunk.

    Returns:
        The path of the installer.

    Raises:
        InterruptedError: The download was cancelled.
        OSError: The connection failed or the file could not be written.
        ValueError: Size or hash does not match.
    """
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"ClipFlow-{uuid4().hex[:12]}"
    destination.mkdir(mode=0o700)
    package = destination / release.name
    partial = destination / "download.part"
    try:
        with urlopen(release.url, timeout=15) as response, partial.open("xb") as output:
            _transfer(response, release, stop, progress, output)
        publish_new(partial, package)
        return package
    except Exception:
        partial.unlink(missing_ok=True)
        destination.rmdir()
        raise


def verify_package(package: Path, release: Release, stop: Event) -> Path:
    """Check an earlier download again before presenting it as ready, and return its path.

    Raises:
        InterruptedError: The check was cancelled.
        ValueError: Size or hash does not match.
    """
    with package.open("rb") as source:
        _transfer(source, release, stop, lambda _: None)
    return package


def install_windows(package: Path, release: Release, stop: Event) -> None:
    """Check the installer under a read lock and start the interactive upgrade.

    Raises:
        InterruptedError: The check was cancelled.
        OSError: This is not Windows.
        ValueError: Size or hash does not match.
    """
    if sys.platform != "win32":
        raise OSError("This installer requires Windows.")

    import _winapi
    import msvcrt

    # FILE_SHARE_READ only. Keep the handle until Windows has opened the executable.
    handle = _winapi.CreateFile(str(package), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 0, 0)
    with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY), "rb") as source:
        _transfer(source, release, stop, lambda _: None)
        target = Path(sys.executable).parent
        popen(
            [str(package), f"/DIR={target}", "/NORESTART", "/NOCLOSEAPPLICATIONS"],
            cwd=package.parent,
        )
