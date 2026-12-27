# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec building ClipFlow, clipflow and clipflow-mcp in one shared folder."""

import importlib.util
import os
import runpy
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

SPEC_DIR = Path(SPECPATH).resolve()  # type: ignore[name-defined]
runtime_files = runpy.run_path(str(SPEC_DIR / "bundle_files.py"))["runtime_files"]
ROOT = SPEC_DIR.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
APP_VERSION = PYPROJECT["project"]["version"]
BUNDLE_ML = os.environ.get("CLIPFLOW_BUNDLE_ML") == "1"
BUNDLE_ONNX = os.environ.get("CLIPFLOW_BUNDLE_ONNX", "1") != "0"

# Non-Python assets listed in pyproject.toml [tool.setuptools.package-data].
ASSET_FILES = (
    ("clipflow/setup/onnx_models.json", "clipflow/setup"),
    ("clipflow/setup/project-agents.md", "clipflow/setup"),
    # Blender opens these scripts as files, so a copy inside the Python archive is not enough.
    ("clipflow/picture/blender/device_runtime.py", "clipflow/picture/blender"),
    ("clipflow/picture/blender/kept_runtime.py", "clipflow/picture/blender"),
    ("clipflow/picture/blender/live_runtime.py", "clipflow/picture/blender"),
    ("clipflow/picture/blender/scene_runtime.py", "clipflow/picture/blender"),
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
if os.environ.get("CLIPFLOW_STAGE_FFMPEG") == "1" and staged_bin.is_dir():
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
    "coverage",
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

if sys.platform == "win32" and not BUNDLE_ML:
    # The standard build uses librosa for beat analysis, not clustering.
    # Hub downloads support HTTPS without Xet. Numba uses Pygments for diagnostics.
    excludes += ["sklearn", "hf_xet", "pygments"]
    # Requests only needs its legacy PyOpenSSL fallback on Python without SNI.
    import ssl

    if ssl.HAS_SNI:
        excludes += ["urllib3.contrib.pyopenssl", "cryptography"]

if sys.platform == "win32":
    app_icon = str(ROOT / "clipflow" / "live" / "window" / "clipflow.ico")
elif sys.platform == "darwin":
    icns = ROOT / "build" / "packaging" / "clipflow.icns"
    app_icon = str(icns) if icns.is_file() else None
else:
    app_icon = None

runtime_hooks = [str(SPEC_DIR / "rthook_clipflow.py")]
pathex = [str(ROOT)]


entry_points = [SPEC_DIR / "launch_live.py", ROOT / "clipflow/cli.py", ROOT / "clipflow/agent/mcp_server.py"]
analysis = Analysis(
    [str(path) for path in entry_points],
    pathex=pathex,
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=runtime_hooks,
    excludes=excludes,
    noarchive=False,
)


def _scripts(entry_point):
    # Keep the runtime hooks in their original order and execute just one main script.
    scripts = [item for item in analysis.scripts if Path(item[1]) not in entry_points or Path(item[1]) == entry_point]
    if Path(scripts[-1][1]) != entry_point:
        raise RuntimeError(f"Missing entry point: {entry_point}")
    return scripts


shared = PYZ(analysis.pure)
# Each bootloader needs a PYZ entry, but all three can read one external archive.
launcher = PYZ([])
bootstrap = launcher.dependencies
index = next(i for i, entry in enumerate(bootstrap) if entry[0] == "pyiboot01_bootstrap")
bootstrap.insert(index, ("shared_archive", str(SPEC_DIR / "shared_archive.py"), "PYSOURCE"))

exe_live = EXE(  # type: ignore[name-defined]
    launcher,
    _scripts(entry_points[0]),
    [],
    exclude_binaries=True,
    name="ClipFlowLive" if sys.platform in ("win32", "darwin") else "ClipFlow",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon=app_icon,
)
exe_cli = EXE(  # type: ignore[name-defined]
    launcher,
    _scripts(entry_points[1]),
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
    launcher,
    _scripts(entry_points[2]),
    [],
    exclude_binaries=True,
    name="clipflow-mcp",
    debug=False,
    strip=False,
    upx=False,
    console=True,
    icon=app_icon,
)

all_binaries = analysis.binaries
if sys.platform == "win32":
    # PATH can supply incompatible OpenSSL and runtime DLLs from unrelated apps.
    import PySide6

    python_dlls = Path(sys.base_prefix) / "DLLs"
    qt_dir = Path(PySide6.__file__).parent
    runtime = {
        path.name.lower(): str(path)
        for folder, pattern in (
            (python_dlls, "libssl-*.dll"),
            (python_dlls, "libcrypto-*.dll"),
            (qt_dir, "vcruntime140*.dll"),
            (qt_dir, "msvcp140*.dll"),
        )
        for path in folder.glob(pattern)
    }
    # Live uses raster widgets and QVideoSink. Only the unused Qt virtual keyboard
    # plugin brings in Qt Quick, QML and OpenGL. Windows supplies its own keyboard.
    unused = {
        "pyside6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll",
        "pyside6/qt6virtualkeyboard.dll",
        "pyside6/qt6quick.dll",
        "pyside6/qt6qml.dll",
        "pyside6/qt6qmlmeta.dll",
        "pyside6/qt6qmlmodels.dll",
        "pyside6/qt6qmlworkerscript.dll",
        "pyside6/qt6opengl.dll",
        "pyside6/opengl32sw.dll",
        # The Python binding embeds the runtime. The standalone C API is separate.
        "onnxruntime/capi/onnxruntime.dll",
    }
    # Windows 10 and later supply the Universal CRT and API sets.
    all_binaries = [
        (name, runtime.get(name.lower(), source), kind)
        for name, source, kind in all_binaries
        if not name.lower().startswith("api-ms-win-") and name.lower() != "ucrtbase.dll"
        and Path(name).as_posix().lower() not in unused
    ]
all_datas = list(analysis.datas)
all_datas.append(("clipflow.pyz", shared.name, "DATA"))

# project_skills uses pyproject.toml to locate resources without wheel metadata.
resources = ["pyproject.toml"]
for folder, files in PYPROJECT["tool"]["setuptools"]["data-files"].items():
    if folder.startswith("share/clipflow/"):
        resources.extend(files)
all_datas.extend((name, str(ROOT / name), "DATA") for name in resources)

coll = COLLECT(  # type: ignore[name-defined]
    exe_live,
    exe_cli,
    exe_mcp,
    runtime_files([*all_binaries, *all_datas]),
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
            # COLLECT also contains console tools. Finder must start the foreground player.
            "CFBundleExecutable": "ClipFlowLive",
            "LSBackgroundOnly": False,
            "CFBundleDisplayName": "ClipFlow",
            "CFBundleName": "ClipFlow",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "14.0",
        },
    )
