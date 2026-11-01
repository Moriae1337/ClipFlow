"""Diagnostic failures never replace generation results or exception state."""

import logging

import pytest

from clipflow import observability


def test_failed_progress_replace_cleans_temporary_and_disables_later_writes(monkeypatch, tmp_path):
    calls = []

    def fail(*args):
        calls.append(args)
        raise PermissionError("injected denial")

    monkeypatch.setattr(observability.os, "replace", fail)
    reporter = observability.ProgressReporter(tmp_path / "progress.json")
    reporter(10, "first")
    reporter(100, "last", "success")
    assert len(calls) == 1
    assert list(tmp_path.glob("progress-*.tmp")) == []


def test_progress_cleanup_failure_is_suppressed(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("injected cleanup failure")

    with monkeypatch.context() as context:
        context.setattr(observability.os, "replace", fail)
        context.setattr(observability.os, "unlink", fail)
        observability.ProgressReporter(tmp_path / "progress.json")(10, "first")
    # Remove intentionally stranded test files after restoring real unlink.
    for temporary in tmp_path.glob("progress-*.tmp"):
        temporary.unlink()


@pytest.mark.parametrize("open_failure", [False, True])
def test_logging_restores_levels_and_handlers_after_body_exception(monkeypatch, tmp_path, open_failure):
    root = logging.getLogger()
    project = logging.getLogger("clipflow")
    levels = [(handler, handler.level) for handler in root.handlers]
    original_project = project.level
    original_handlers = list(root.handlers)

    if open_failure:
        def fail(*args, **kwargs):
            raise OSError("injected log open failure")
        monkeypatch.setattr(observability.logging, "FileHandler", fail)
    with pytest.raises(RuntimeError, match="body failure"):
        with observability.run_logging(tmp_path / "run.log", "offline", level="DEBUG"):
            assert project.level == logging.DEBUG
            raise RuntimeError("body failure")
    assert list(root.handlers) == original_handlers
    assert project.level == original_project
    assert [(handler, handler.level) for handler, _ in levels] == levels
