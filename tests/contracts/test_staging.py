"""Files moved into a workspace must stay readable for every client allowed to read that workspace."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from clipflow.core.files import StagingDirectory

ROOT = Path(__file__).resolve().parents[2] / "clipflow"


def test_workspace_staging_never_uses_private_directories():
    private = re.compile(r"(TemporaryDirectory|mkdtemp)\([^)]*\bdir=")
    found = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py") if private.search(p.read_text(encoding="utf-8"))]
    assert not found


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_moved_file_keeps_the_rights_of_its_destination(tmp_path):
    def rights(path):
        text = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout
        return sorted(line.replace(str(path), "").strip() for line in text.splitlines() if ":(" in line)

    # A workspace grants a sandbox group access; S-1-5-32-545 is the built-in Users group.
    subprocess.run(["icacls", str(tmp_path), "/grant", "*S-1-5-32-545:(OI)(CI)(M)"], check=True, capture_output=True)
    (tmp_path / "plain.mp4").write_bytes(b"x")
    with StagingDirectory(dir=tmp_path) as folder:
        staged = Path(folder) / "staged.mp4"
        staged.write_bytes(b"x")
        staged.rename(tmp_path / "moved.mp4")
    assert rights(tmp_path / "moved.mp4") == rights(tmp_path / "plain.mp4")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["moved.mp4", "plain.mp4"]


def test_cleanup_handles_read_only_files_and_a_moved_directory(tmp_path):
    with StagingDirectory(dir=tmp_path, prefix=".stage-") as folder:
        assert Path(folder).name.startswith(".stage-")
        (Path(folder) / "locked").write_bytes(b"x")
        (Path(folder) / "locked").chmod(0o444)
    assert not list(tmp_path.iterdir())
    with StagingDirectory(dir=tmp_path) as folder:
        Path(folder).rename(tmp_path / "published")
    assert [p.name for p in tmp_path.iterdir()] == ["published"]
