"""Exercise GitHub update discovery, transfer and installer handoff without a network."""

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from clipflow.setup import updates

PACKAGE = b"installer bytes"
DIGEST = hashlib.sha256(PACKAGE).hexdigest()
NAME = "ClipFlow-0.10.0-windows-x64-setup.exe"
RELEASE = updates.Release("0.10.0", NAME, len(PACKAGE), DIGEST)


@pytest.fixture
def metadata(monkeypatch: pytest.MonkeyPatch) -> dict:
    data = dict(tag_name="v0.10.0", draft=False, prerelease=False, assets=[
        dict(name="ClipFlowSetup.exe", state="uploaded"),
        dict(name=NAME, state="uploaded", digest="sha256:" + DIGEST, size=len(PACKAGE),
             browser_download_url="https://example.org/other.exe"),
    ])
    monkeypatch.setattr(updates, "urlopen", lambda request, timeout: io.BytesIO(json.dumps(data).encode()))
    return data


def test_full_installer_from_fixed_repository(metadata: dict) -> None:
    release = updates.latest("win32", "0.9.9")
    assert release == RELEASE
    assert release.url == f"https://github.com/Moriae1337/ClipFlow/releases/download/v0.10.0/{NAME}"


@pytest.mark.parametrize("tag,flag", [("v0.9.9", ""), ("v0.9.8", ""), ("v1.0.0", "draft"),
                                     ("v1.0.0-beta", "prerelease")])
def test_only_newer_stable_versions(metadata: dict, tag: str, flag: str) -> None:
    metadata.update(tag_name=tag)
    metadata[flag] = True
    assert updates.latest("win32", "0.9.9") is None


@pytest.mark.parametrize("change", [dict(digest=None), dict(size=0), dict(name="../other.exe"),
                                    dict(state="open"), dict(digest="sha256:short")])
def test_invalid_asset(metadata: dict, change: dict) -> None:
    metadata["assets"][1].update(change)
    with pytest.raises(ValueError):
        updates.latest("win32", "0.9.9")


@pytest.mark.parametrize("platform,name", [("darwin", "ClipFlow-0.10.0-macos-arm64.dmg"),
                                          ("linux", "ClipFlow-0.10.0-linux-x86_64.tar.xz"),
                                          ("deb", "clipflow_0.10.0_amd64.deb")])
def test_platform_packages(metadata: dict, platform: str, name: str) -> None:
    metadata["assets"][1]["name"] = name
    assert updates.latest(platform, "0.9.9").name == name


@pytest.mark.parametrize("payload", [PACKAGE, PACKAGE[:-1], PACKAGE + b"x", b"x" * len(PACKAGE), None])
def test_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes | None) -> None:
    monkeypatch.setattr(updates, "urlopen", lambda url, timeout: io.BytesIO(payload or PACKAGE))
    stop = Event()
    progress = []
    if payload is None:
        stop.set()
    if payload == PACKAGE:
        path = updates.download(RELEASE, tmp_path, stop, progress.append)
        assert path.name == NAME and path.read_bytes() == PACKAGE
        assert progress[-1] == 100
    else:
        with pytest.raises(InterruptedError if payload is None else ValueError):
            updates.download(RELEASE, tmp_path, stop, progress.append)
        assert not list(tmp_path.iterdir())


def test_windows_installer_rejects_other_platforms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(OSError, match="requires Windows"):
        updates.install_windows(tmp_path / NAME, RELEASE, Event())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_installer_is_verified_and_locked_at_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / NAME
    calls = []

    def launch(args: list[str], cwd: Path, stdin: int) -> None:
        assert stdin == subprocess.DEVNULL
        assert cwd == tmp_path
        with pytest.raises(PermissionError):
            package.write_bytes(b"replacement")
        calls.append(args)

    monkeypatch.setattr(subprocess, "Popen", launch)
    package.write_bytes(b"replacement")
    with pytest.raises(ValueError):
        updates.install_windows(package, RELEASE, Event())
    assert not calls
    package.write_bytes(PACKAGE)
    updates.install_windows(package, RELEASE, Event())
    assert calls == [[str(package), f"/DIR={Path(sys.executable).parent}", "/NORESTART", "/NOCLOSEAPPLICATIONS"]]
