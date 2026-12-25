"""Check host-scoped grants for graphics render inputs."""

import json

import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.graphics.graphics_revisions import (
    graphics_approval,
    load_grants,
    scene_grant,
    scene_hashes,
)


@pytest.mark.parametrize("entry", ["scene.py"])
def test_grant_only_allows_reviewed_controls_and_files(tmp_path, entry):
    ws = Workspace(tmp_path)
    scene = tmp_path / "input"
    scene.mkdir()
    (scene / entry).write_bytes(b"code")
    (scene / "local").write_bytes(b"asset")
    values = dict(title="Start", ink="#ffaabb", delay=1)
    files = scene_hashes(ws, "input", ("local",), entry)
    grant = scene_grant(entry, files, values, dict(title="text", ink="color"))
    grants = load_grants(json.dumps([grant]))

    def check(**changes):
        return graphics_approval(ws, "input", ("local",), values | changes, entry, grants)

    before, allowed = check()
    after, revised = check(title="AFTERSHOCK", ink="#00f5ff")
    assert allowed and revised and before != after
    for changes in [dict(title="../file"), dict(title="x" * 129), dict(ink="red"),
                    dict(title=None), dict(delay=2), dict(extra=True)]:
        assert not check(**changes)[1]
    assert not graphics_approval(ws, "input", (), values, entry, grants)[1]
    (scene / "local").write_bytes(b"changed")
    assert not check()[1]
    (scene / "local").write_bytes(b"asset")
    (scene / entry).write_bytes(b"new code")
    assert not check()[1]


@pytest.mark.parametrize("raw", ["*", '[{"digest":"*","controls":null}]'])
def test_invalid_configuration_never_grants_access(raw):
    assert load_grants(raw) == ()
