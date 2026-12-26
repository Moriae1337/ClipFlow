"""Check when the sound search model is loaded ahead of the first search."""

import threading

import pytest

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx import sound_search


@pytest.fixture
def loads(monkeypatch, tmp_path):
    done, queries = threading.Event(), []

    class Backend:
        def __init__(self, ws):
            pass

        def text(self, query):
            queries.append(query)
            done.set()

    monkeypatch.setattr(sound_search, "_warmed", False)
    monkeypatch.setattr(sound_search, "ClapBackend", Backend)
    monkeypatch.setattr(sound_search, "available_memory", lambda: 8 * 1024**3)
    monkeypatch.delenv("CLIPFLOW_CLAP_DIR", raising=False)
    monkeypatch.setattr(sound_search, "model_directory", lambda ws: tmp_path)
    return done, queries


def _finish():
    for thread in threading.enumerate():
        if thread.name == "sfx-warm-up":
            thread.join(5)


def test_model_loads_once_per_process(loads, tmp_path):
    done, queries = loads
    for _ in range(3):
        sound_search.warm_up(Workspace(tmp_path))
    assert done.wait(5)
    _finish()
    assert len(queries) == 1


def test_warm_up_prepares_both_libraries_once_even_if_one_fails(loads, tmp_path, monkeypatch):
    from clipflow.sound.sfx import registry

    ws = Workspace(tmp_path)
    ws.detached_sfx = True
    requests = []

    def control(local, backend, action):
        requests.append((local.folders, action))
        if local.folders == ["mine"]:
            raise OSError("Folder unavailable")

    monkeypatch.setattr(registry, "default_folders", lambda: ["mine", "shared:sfx"])
    monkeypatch.setattr(sound_search.service(ws), "control", control)
    sound_search.warm_up(ws)
    sound_search.warm_up(ws)
    _finish()
    assert requests == [(["mine"], "search"), (["shared:sfx"], "search")]
    assert loads[1] == ["impact"]


def test_little_memory_or_a_failure_only_skips_the_preparation(loads, tmp_path, monkeypatch):
    _, queries = loads
    ws = Workspace(tmp_path)
    ws.detached_sfx = True
    calls = []
    monkeypatch.setattr(sound_search, "_prepare_indexes", lambda *args: calls.append(args))
    monkeypatch.setattr(sound_search, "available_memory", lambda: 2 * 1024**3)
    sound_search.warm_up(ws)
    _finish()
    assert not queries and not calls

    def broken(ws):
        raise ValueError("Invalid CLAP folder.")

    monkeypatch.setattr(sound_search, "_warmed", False)
    monkeypatch.setattr(sound_search, "model_directory", broken)
    sound_search.warm_up(Workspace(tmp_path))
    _finish()
    assert not queries
