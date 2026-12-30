"""Temporary Windows replacement locks must not discard an atomic publication."""

import json
import time
from unittest.mock import Mock

import pytest

from clipflow.core import files

pytestmark = pytest.mark.core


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


@pytest.mark.parametrize("code,expected_calls", [(5, 4), (32, 4), (13, 1)])
def test_permanent_or_unrelated_permission_error_preserves_original(
    tmp_path, monkeypatch, code, expected_calls
):
    destination = tmp_path / "state.json"
    destination.write_text("original")
    fail = Mock(side_effect=locked(code))
    monkeypatch.setattr(files.os, "replace", fail)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    with pytest.raises(PermissionError):
        files.write_json_atomic(destination, {"new": True})
    assert fail.call_count == expected_calls and destination.read_text() == "original"
    assert list(tmp_path.iterdir()) == [destination]
