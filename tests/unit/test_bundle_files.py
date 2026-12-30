"""Protect runtime dependencies when reducing the frozen package."""

import runpy
from pathlib import Path

from tests.helpers.paths import PROJECT_ROOT


def _filter():
    return runpy.run_path(str(PROJECT_ROOT / "packaging" / "bundle_files.py"))["runtime_files"]


def test_filter_only_targets_unused_files():
    keep = [
        "PySide6/plugins/multimedia/ffmpegmediaplugin.dll",
        "av.libs/avcodec.dll",
        "cv2/cv2.pyd",
        "sklearn/tree/_tree.pyd",
        "clipflow/translations/example.qm",
        "other/config.h",
    ]
    omit = [
        r"PySide6\translations\qtbase_de.qm",
        "sklearn/src/header.h",
        "sklearn/utils/helper.pyx",
        "cv2/opencv_videoio_ffmpeg500_64.dll",
    ]
    entries = [(name, name, "DATA") for name in keep + omit]
    assert _filter()(entries) == entries[: len(keep)]


def test_nested_runtime_requires_matching_root_image(tmp_path, monkeypatch):
    runtime_files = _filter()
    monkeypatch.setitem(runtime_files.__globals__, "_runtime_image", Path.read_bytes)
    root = tmp_path / "root.dll"
    nested = tmp_path / "nested.dll"
    root.write_bytes(b"first version")
    nested.write_bytes(b"other version")
    primary = ("MSVCP140.dll", str(root), "BINARY")
    copy = ("shiboken6/msvcp140.dll", str(nested), "BINARY")
    assert runtime_files([copy]) == [copy]
    assert runtime_files([copy, primary]) == [copy, primary]
    nested.write_bytes(root.read_bytes())
    assert runtime_files([copy, primary]) == [primary]
