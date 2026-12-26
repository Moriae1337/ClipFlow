# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec building ClipFlow, clipflow and clipflow-mcp in one shared folder."""

import importlib.util
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

SPEC_DIR = Path(SPECPATH).resolve()  # type: ignore[name-defined]
ROOT = SPEC_DIR.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
APP_VERSION = PYPROJECT["project"]["version"]
BUNDLE_ML = os.environ.get("CLIPFLOW_BUNDLE_ML") == "1"
BUNDLE_ONNX = os.environ.get("CLIPFLOW_BUNDLE_ONNX", "1") != "0"

# Non-Python assets listed in pyproject.toml [tool.setuptools.package-data].
ASSET_FILES = (
    ("clipflow/setup/onnx_models.json", "clipflow/setup"),
    ("clipflow/sound/bandit_model/LICENSE", "clipflow/sound/bandit_model"),
    ("clipflow/picture/effects/visual_recipes.json", "clipflow/picture/effects"),
    ("clipflow/live/window/clipflow.svg", "clipflow/live/window"),
    ("clipflow/live/window/clipflow.ico", "clipflow/live/window"),
    ("clipflow/live/window/panels/arrow.svg", "clipflow/live/window/panels"),
)
datas = [(str(ROOT / src), dest) for src, dest in ASSET_FILES if (ROOT / src).is_file()]
binaries = []

# Optional pre-staged FFmpeg/FFprobe binaries placed by packaging/build.py.
staged_bin = ROOT / "build" / "packaging" / "bin"
if staged_bin.is_dir():
    for tool in staged_bin.iterdir():
        if tool.is_file():
            binaries.append((str(tool), "bin"))

# Bundle ONNX Runtime automatically when present in the active build environment.
if BUNDLE_ONNX and importlib.util.find_spec("onnxruntime") is not None:
    datas += collect_data_files("onnxruntime")
    binaries += collect_dynamic_libs("onnxruntime")

# Keep soundfile's native libsndfile binary available across platforms.
if importlib.util.find_spec("soundfile") is not None:
    datas += collect_data_files("soundfile")
    binaries += collect_dynamic_libs("soundfile")

hiddenimports = [
    # Dynamic CLI dispatch targets in clipflow/cli.py.
    "clipflow.agent.live_command",
    "clipflow.agent.blender_command",
    # Entry points reachable through MCP, workers or subprocesses.
    "clipflow.agent.mcp_server",
    "clipflow.agent.scene_grant",
    "clipflow.live.window.main",
    "clipflow.setup.models",
    "clipflow.sound.sfx.worker",
    "clipflow.doctor",
    "clipflow.sdk",
    # Loaded explicitly at startup to avoid Windows BLAS worker-thread deadlocks.
    "scipy.signal",
    # Platform credential stores discovered dynamically by keyring.
    "keyring.backends.chainer",
    "keyring.backends.fail",
]
if sys.platform == "win32":
    hiddenimports.append("keyring.backends.Windows")
elif sys.platform == "darwin":
    hiddenimports.append("keyring.backends.macOS")
else:
    hiddenimports.append("keyring.backends.SecretService")

hiddenimports += collect_submodules("clipflow.agent.mcp")

excludes = [
    "pytest",
    "mypy",
    "ruff",
    "pre_commit",
    "IPython",
    "tkinter",
    "matplotlib",
]
if not BUNDLE_ML:
    excludes += [
        "torch",
        "torchvision",
        "torchaudio",
        "transformers",
        "sentence_transformers",
        "demucs",
        "sam2",
        "tensorflow",
    ]
if not BUNDLE_ONNX:
    excludes.append("onnxruntime")

if sys.platform == "win32":
    app_icon = str(ROOT / "clipflow" / "live" / "window" / "clipflow.ico")
elif sys.platform == "darwin":
    icns = ROOT / "build" / "packaging" / "clipflow.icns"
    app_icon = str(icns) if icns.is_file() else None
else:
    app_icon = None

runtime_hooks = [str(SPEC_DIR / "rthook_clipflow.py")]
pathex = [str(ROOT)]


def _analyze(script: Path) -> Analysis:  # type: ignore[name-defined]
    return Analysis(  # type: ignore[name-defined]
        [str(script)],
        pathex=pathex,
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        hookspath=[],
        runtime_hooks=runtime_hooks,
        excludes=excludes,
        noarchive=False,
    )


def _dedupe(items):
    seen = set()
    result = []
    for entry in items:
        key = (entry[0], entry[2] if len(entry) > 2 else "")
        if key not in seen:
            seen.add(key)
            result.append(entry)
    return result


a_live = _analyze(SPEC_DIR / "launch_live.py")
a_cli = _analyze(ROOT / "clipflow" / "cli.py")
a_mcp = _analyze(ROOT / "clipflow" / "agent" / "mcp_server.py")

pyz_live = PYZ(a_live.pure)  # type: ignore[name-defined]
pyz_cli = PYZ(a_cli.pure)  # type: ignore[name-defined]
pyz_mcp = PYZ(a_mcp.pure)  # type: ignore[name-defined]

exe_live = EXE(  # type: ignore[name-defined]
    pyz_live,
    a_live.scripts,
    [],
    exclude_binaries=True,
    name="ClipFlowLive" if sys.platform == "win32" else "ClipFlow",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon=app_icon,
)
exe_cli = EXE(  # type: ignore[name-defined]
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name="clipflow",
    debug=False,
    strip=False,
    upx=False,
    console=True,
    icon=app_icon,
)
exe_mcp = EXE(  # type: ignore[name-defined]
    pyz_mcp,
    a_mcp.scripts,
    [],
    exclude_binaries=True,
    name="clipflow-mcp",
    debug=False,
    strip=False,
    upx=False,
    console=True,
    icon=app_icon,
)

all_binaries = _dedupe([*a_live.binaries, *a_cli.binaries, *a_mcp.binaries])
all_datas = _dedupe([*a_live.datas, *a_cli.datas, *a_mcp.datas])

coll = COLLECT(  # type: ignore[name-defined]
    exe_live,
    exe_cli,
    exe_mcp,
    all_binaries,
    all_datas,
    strip=False,
    upx=False,
    name="ClipFlow",
)

if sys.platform == "darwin":
    app = BUNDLE(  # type: ignore[name-defined]
        coll,
        name="ClipFlow.app",
        icon=app_icon,
        bundle_identifier="dev.clipflow.app",
        info_plist={
            "CFBundleDisplayName": "ClipFlow",
            "CFBundleName": "ClipFlow",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0",
        },
    )
