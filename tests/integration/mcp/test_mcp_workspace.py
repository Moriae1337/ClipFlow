"""MCP inputs and outputs cannot escape their configured media workspace."""

import pytest

pytestmark = pytest.mark.core


def test_named_workspaces_are_separate_and_removal_preserves_media(tmp_path, monkeypatch):
    from clipflow.application import workspaces
    from clipflow.application.mcp.workspace import Workspace

    registry = tmp_path / "config" / "workspaces.json"
    monkeypatch.setattr(workspaces, "_registry", lambda: registry)
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    (b / "clip.mp4").touch()
    workspaces.add_workspace("a", a)
    workspaces.add_workspace("b", b)
    with pytest.raises(ValueError):
        workspaces.add_workspace("disk", tmp_path.parents[-1])
    with pytest.raises(ValueError):
        workspaces.add_workspace("a", b)
    child = a / "child"
    child.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        workspaces.add_workspace("child", child)
    with pytest.raises(ValueError):
        Workspace(workspaces.registered_workspace("a")).video(str(b / "clip.mp4"))
    workspaces.remove_workspace("b")
    assert (b / "clip.mp4").is_file()
    with pytest.raises(ValueError, match="Unknown"):
        workspaces.registered_workspace("b")
    a.rename(tmp_path / "old")
    a.mkdir()
    with pytest.raises(ValueError, match="changed"):
        workspaces.registered_workspace("a")


def test_media_paths_and_exclusive_runs(tmp_path):
    from clipflow.application.mcp.workspace import Workspace

    video = tmp_path / "відео sample.mp4"
    video.touch()
    music = tmp_path / "music.wav"
    music.touch()
    (tmp_path / ".env").touch()
    workspace = Workspace(tmp_path)
    assert workspace.video(video.name) == video.resolve()
    assert workspace.audio(str(music)) == music.resolve()
    run = workspace.create_run("abc123")
    assert run == tmp_path / "output" / "mcp" / "abc123"
    with pytest.raises(FileExistsError):
        workspace.create_run("abc123")
    for path in ("../outside.mp4", ".env", "missing.mp4"):
        with pytest.raises((ValueError, FileNotFoundError)):
            workspace.video(path)
    video.with_suffix(".edit_plan.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="generated"):
        workspace.video(video.name)
    assert workspace.video(video.name, allow_generated=True) == video.resolve()
    with pytest.raises(ValueError):
        workspace.create_run("../escape")


def test_workspace_cache_locations(tmp_path, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.infrastructure.cache_store import default_cache_dir

    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    roots = [tmp_path / name / "project" for name in ("a", "b")]
    for root in roots:
        root.mkdir(parents=True)
    a, b = map(Workspace, roots)
    assert a.cache_path("mcp") == roots[0] / ".clipflow-cache" / "mcp"
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    first = a.cache_path("mcp")
    assert first.is_relative_to(tmp_path / "cache" / "workspaces")
    assert first == Workspace(roots[0]).cache_path("mcp") != b.cache_path("mcp")
    override = tmp_path / "custom"
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(override))
    assert default_cache_dir() == override
    assert a.cache_path("mcp").is_relative_to(override)
    assert not override.exists()


def test_configured_catalog_is_scoped_to_one_workspace(tmp_path, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    ws = Workspace(a)
    db = ws.catalog()
    assert db.is_relative_to(tmp_path / "library" / "workspaces")
    assert ws.catalog(db) == db
    assert ws.catalog("local.db") == a / "local.db"
    with pytest.raises(ValueError, match="workspace"):
        Workspace(b).catalog(db)
    with pytest.raises(ValueError, match="workspace"):
        ws.contained(db)
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "custom"))
    assert ws.catalog().is_relative_to(tmp_path / "custom")


def test_symlink_cannot_bypass_source_or_output_boundary(tmp_path, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace

    root, outside = tmp_path / "workspace", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.mp4").touch()
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires unavailable Windows privilege")
    workspace = Workspace(root)
    with pytest.raises(ValueError, match="workspace"):
        workspace.video("linked/secret.mp4")
    (root / "output").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="workspace"):
        workspace.create_run("abc123")
    monkeypatch.setenv("CLIPFLOW_CACHE_DIR", str(root / "linked"))
    with pytest.raises(ValueError, match="cache"):
        workspace.cache_path("clap", "test.json")
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(root / "linked"))
    with pytest.raises(ValueError, match="library"):
        workspace.catalog()


def _fake_resolution(monkeypatch, name, result):
    from pathlib import Path

    real = Path.resolve

    def resolve(self, strict=False):
        return Path(result(real(self))) if self.name == name else real(self, strict)

    monkeypatch.setattr(Path, "resolve", resolve)


def test_extended_length_windows_paths_stay_inside_workspace(tmp_path, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace

    workspace = Workspace(tmp_path)
    journal = tmp_path / "output" / "batch.sqlite3-wal"
    journal.parent.mkdir()
    journal.touch()
    _fake_resolution(monkeypatch, journal.name, lambda real: "\\\\?\\" + str(real))
    assert workspace.contained(journal) == journal


def test_file_deleted_during_check_is_judged_by_its_folder(tmp_path, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace

    inside, outside = tmp_path / "workspace", tmp_path / "outside"
    inside.mkdir()
    outside.mkdir()
    workspace = Workspace(inside)
    # NTFS reports open files being deleted under a hidden system folder.
    _fake_resolution(monkeypatch, "batch.sqlite3-shm", lambda real: r"\\?\C:\$Extend\$Deleted\0001")
    assert workspace.contained(inside / "batch.sqlite3-shm") == inside / "batch.sqlite3-shm"
    with pytest.raises(ValueError, match="inside the configured workspace"):
        workspace.contained(outside / "batch.sqlite3-shm")
