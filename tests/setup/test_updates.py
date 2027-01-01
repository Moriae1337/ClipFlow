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
