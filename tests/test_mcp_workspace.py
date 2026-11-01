"""MCP inputs and outputs cannot escape their configured media workspace."""

import pytest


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


def test_symlink_cannot_bypass_source_or_output_boundary(tmp_path):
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
