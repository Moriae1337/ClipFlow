"""Check that finished files appear once, without hard links and without replacing others."""

import os

import pytest

from clipflow.core import files
from clipflow.core.files import write_json_atomic


@pytest.mark.parametrize("links", [True, False])
def test_publishing_outside_windows_works_on_disks_with_and_without_hard_links(tmp_path, monkeypatch, links):
    staged, target = str(tmp_path / "staged"), str(tmp_path / "ready")

    def publish(text):
        with open(staged, "w") as file:
            file.write(text)
        with monkeypatch.context() as patch:
            patch.setattr(files.os, "name", "posix")
            if not links:  # An exFAT disk, as many external drives are.
                patch.setattr(files.os, "link", lambda *_: (_ for _ in ()).throw(OSError(95, "Not supported")))
            files.publish_new(staged, target)

    publish("first")
    assert [path.name for path in tmp_path.iterdir()] == ["ready"] and os.stat(target).st_nlink == 1
    with pytest.raises(FileExistsError):
        publish("second")
    assert open(target).read() == "first"


def test_new_reports_are_saved_where_hard_links_are_denied(tmp_path, monkeypatch):
    def denied(*_):
        raise PermissionError(13, "Access is denied", None, 5)

    monkeypatch.setattr(os, "link", denied)
    write_json_atomic(tmp_path / "stems.json", {"a": 1}, overwrite=False)
    with pytest.raises(FileExistsError):
        write_json_atomic(tmp_path / "stems.json", {"a": 2}, overwrite=False)
    assert "1" in (tmp_path / "stems.json").read_text()
    assert [path.name for path in tmp_path.iterdir()] == ["stems.json"]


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
