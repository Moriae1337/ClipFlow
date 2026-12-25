"""Check server-configured graphics paths without running Node.js."""

import pytest

from clipflow.core.paths import hyperframes_paths


@pytest.fixture
def configured(tmp_path, monkeypatch):
    node = tmp_path / "Node Runtime" / "node.exe"
    node.parent.mkdir()
    node.touch()
    cli = tmp_path / "hyperframes.mjs"
    cli.touch()
    monkeypatch.setenv("CLIPFLOW_NODE_EXE", str(node))
    monkeypatch.setenv("CLIPFLOW_HYPERFRAMES_CLI", str(cli))
    return node, cli


@pytest.mark.parametrize("name", ["CLIPFLOW_HYPERFRAMES_CLI"])
def test_missing_graphics_configuration(configured, name, monkeypatch, tmp_path):
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match=name):
        hyperframes_paths()
    monkeypatch.setenv(name, str(tmp_path / "missing.mjs"))
    with pytest.raises(FileNotFoundError, match=name):
        hyperframes_paths()


def test_relative_node_path(configured, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_NODE_EXE", "node.exe")
    with pytest.raises(ValueError, match="absolute path"):
        hyperframes_paths()
