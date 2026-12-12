"""Temporary Windows replacement locks must not discard an atomic publication."""

import json
import time

import pytest

from clipflow.infrastructure import json_io

pytestmark = pytest.mark.core


def locked(code):
    error=PermissionError('File is temporarily locked')
    error.winerror=code
    return error


def test_windows_sharing_lock_is_retried_without_rewriting_the_destination(tmp_path,monkeypatch):
    destination=tmp_path/'state.json'
    destination.write_text('{"old":true}')
    replace=json_io.os.replace
    calls=[]
    sleeps=[]
    def transient(source,target):
        calls.append(target)
        if len(calls)<3:
            assert json.loads(destination.read_text())=={'old':True}
            raise locked(32)
        replace(source,target)
    monkeypatch.setattr(json_io.os,'replace',transient)
    monkeypatch.setattr(time,'sleep',sleeps.append)
    json_io.write_json_atomic(destination,{'new':True})
    assert len(calls)==3 and len(sleeps)==2
    assert json.loads(destination.read_text())=={'new':True}


@pytest.mark.parametrize('code,expected_calls',[(5,4),(None,1)])
def test_permanent_or_unrelated_permission_error_preserves_original(tmp_path,monkeypatch,code,expected_calls):
    destination=tmp_path/'state.json'
    destination.write_text('original')
    calls=[]
    def fail(*args):
        calls.append(args)
        raise locked(code)
    monkeypatch.setattr(json_io.os,'replace',fail)
    monkeypatch.setattr(time,'sleep',lambda seconds:None)
    with pytest.raises(PermissionError):
        json_io.write_json_atomic(destination,{'new':True})
    assert len(calls)==expected_calls and destination.read_text()=='original'
    assert list(tmp_path.iterdir())==[destination]
