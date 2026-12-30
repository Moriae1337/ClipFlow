"""Disposable work stays isolated between edits and survives only while in use."""

import os
import subprocess
import sys

import pytest

from clipflow.editing import scratch


def test_cleanup_after_success_and_failure_preserves_other_work(tmp_path):
    source = tmp_path / "original.mp4"
    source.touch()
    with scratch.temporary_work(tmp_path) as active:
        frame = active / "frame.png"
        frame.touch()
        os.utime(active.parent, (1, 1))
        with pytest.raises(RuntimeError, match="encoder failed"):
            with scratch.temporary_work(tmp_path) as failed:
                (failed / "partial.mp4").touch()
                raise RuntimeError("encoder failed")
        assert not failed.parent.exists()
        assert frame.exists()
    assert not active.parent.exists()
    assert source.exists()


def test_next_job_reaps_only_old_abandoned_work(tmp_path):
    subprocess.run([sys.executable, "-c", """
import os
import sys
from clipflow.editing.scratch import temporary_work

with temporary_work(sys.argv[1]) as files:
    (files / "frame.png").touch()
    os._exit(0)
""", str(tmp_path)], check=True)
    parent = tmp_path / "output/.clipflow-tmp"
    orphan, = parent.iterdir()
    other = parent / ("run-" + "a" * 32)
    (other / "files").mkdir(parents=True)
    (other / "files/keep.mp4").touch()
    (other / "owner.scratch.lock").write_bytes(b"unrelated")
    os.utime(other, (1, 1))
    with scratch.temporary_work(tmp_path):
        assert (orphan / "files/frame.png").is_file()
    os.utime(orphan, (1, 1))
    with scratch.temporary_work(tmp_path):
        assert not orphan.exists()
        assert (other / "files/keep.mp4").exists()


def test_failed_cleanup_retries_without_hiding_the_render_error(tmp_path, monkeypatch):
    def busy(_):
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr(scratch.shutil, "rmtree", busy)
        with pytest.raises(ValueError, match="bad frame"):
            with scratch.temporary_work(tmp_path) as files:
                raise ValueError("bad frame")
    os.utime(files.parent, (1, 1))
    with scratch.temporary_work(tmp_path):
        assert not files.parent.exists()
