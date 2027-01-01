import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from clipflow.core import files
from clipflow.core.files import StagingDirectory


def test_cleanup_handles_read_only_files_and_a_moved_directory(tmp_path):
    with StagingDirectory(dir=tmp_path, prefix=".stage-") as folder:
        assert Path(folder).name.startswith(".stage-")
        (Path(folder) / "locked").write_bytes(b"x")
        (Path(folder) / "locked").chmod(0o444)
    assert not list(tmp_path.iterdir())
    with StagingDirectory(dir=tmp_path) as folder:
        Path(folder).rename(tmp_path / "published")
    assert [p.name for p in tmp_path.iterdir()] == ["published"]


@pytest.mark.parametrize("links", [True, False])
def test_publishing_outside_windows_works_on_disks_with_and_without_hard_links(tmp_path, monkeypatch, links):
    staged, target = tmp_path / "staged", tmp_path / "ready"

    def publish(text):
        staged.write_text(text)
        with monkeypatch.context() as patch:
            patch.setattr(files.os, "name", "posix")
            if not links:  # An exFAT disk, as many external drives are.
                patch.setattr(files.os, "link", lambda *_: (_ for _ in ()).throw(OSError(95, "Not supported")))
            files.publish_new(str(staged), str(target))

    publish("first")
    assert [path.name for path in tmp_path.iterdir()] == ["ready"] and target.stat().st_nlink == 1
    with pytest.raises(FileExistsError):
        publish("second")
    assert target.read_text() == "first"


def test_a_brief_denial_is_retried_and_a_lasting_one_is_reported(monkeypatch):
    monkeypatch.setattr(files.time, "sleep", lambda _: None)
    calls = []

    def move(staged, target):
        calls.append(target)
        if len(calls) < 3 or target == "locked":
            error = PermissionError("busy")
            error.winerror = 32
            raise error

    files.move_settled(move, "a", "b")
    assert len(calls) == 3
    with pytest.raises(PermissionError):
        files.move_settled(move, "a", "locked")
    assert len(calls) == 7


def locked(code):
    error = PermissionError("File is temporarily locked")
    error.winerror = code
    return error


def test_windows_sharing_lock_is_retried_without_rewriting_the_destination(tmp_path, monkeypatch):
    destination = tmp_path / "state.json"
    destination.write_text('{"old":true}')
    replace = files.os.replace
    sleep = Mock()

    def transient(source, target):
        if retry.call_count < 3:
            assert json.loads(destination.read_text()) == {"old": True}
            raise locked(32)
        replace(source, target)

    retry = Mock(side_effect=transient)
    monkeypatch.setattr(files.os, "replace", retry)
    monkeypatch.setattr(time, "sleep", sleep)
    files.write_json_atomic(destination, {"new": True})
    assert retry.call_count == 3 and sleep.call_count == 2
    assert json.loads(destination.read_text()) == {"new": True}


def test_metadata_cache_distinguishes_same_size_replacement(tmp_path):
    import os

    read = files.cached_by_file(Path.read_bytes)
    first, second = tmp_path / "video", tmp_path / "other"
    first.write_bytes(b"one")
    assert read(first) == b"one"
    second.write_bytes(b"two")
    stamp = first.stat().st_mtime_ns
    os.utime(second, ns=(stamp, stamp))
    second.replace(first)
    assert read(first) == b"two"
