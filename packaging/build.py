"""Cross-platform build helper for ClipFlow desktop bundles and installers."""

import argparse
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

PACKAGING_DIR = Path(__file__).resolve().parent
ROOT = PACKAGING_DIR.parent
SPEC_FILE = PACKAGING_DIR / "clipflow.spec"
WORK_DIR = ROOT / "build" / "pyinstaller"
STAGING_DIR = ROOT / "build" / "packaging"
DIST_DIR = ROOT / "dist"


def read_version() -> str:
    """Return the package version declared in `pyproject.toml`."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _exe_suffix() -> str:
    return ".exe" if sys.platform == "win32" else ""


def stage_ffmpeg(ffmpeg_dir: Path) -> Path:
    """Copy `ffmpeg` and `ffprobe` from `ffmpeg_dir` into the PyInstaller staging folder.

    Raises:
        FileNotFoundError: Either executable is missing inside `ffmpeg_dir`.
    """
    target = STAGING_DIR / "bin"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    suffix = _exe_suffix()
    for name in ("ffmpeg", "ffprobe"):
        source = ffmpeg_dir / f"{name}{suffix}"
        if not source.is_file():
            raise FileNotFoundError(f"Expected {source}")
        dest = target / source.name
        shutil.copy2(source, dest)
        if sys.platform != "win32":
            dest.chmod(dest.stat().st_mode | 0o755)
    return target


def build_macos_icns(out_path: Optional[Path] = None) -> Path:
    """Convert `clipflow.ico` into a macOS `.icns` file using `sips` and `iconutil`."""
    if sys.platform != "darwin":
        raise RuntimeError("macOS .icns generation requires macOS (sips and iconutil).")
    output = out_path or STAGING_DIR / "clipflow.icns"
    iconset = STAGING_DIR / "clipflow.iconset"
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir(parents=True, exist_ok=True)
    source_png = STAGING_DIR / "clipflow-1024.png"
    ico = ROOT / "clipflow" / "live" / "window" / "clipflow.ico"
    from PIL import Image

    with Image.open(ico) as image:
        image.convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS).save(source_png)
    for size in (16, 32, 128, 256, 512):
        for scale in (1, 2):
            pixels = size * scale
            suffix = "@2x" if scale == 2 else ""
            target = iconset / f"icon_{size}x{size}{suffix}.png"
            subprocess.run(
                ["sips", "-z", str(pixels), str(pixels), str(source_png), "--out", str(target)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(output)], check=True)
    return output


def build_app(*, ffmpeg_dir: Optional[Path], bundle_ml: bool, bundle_onnx: bool, clean: bool) -> Path:
    """Run PyInstaller to produce `dist/ClipFlow` (and `dist/ClipFlow.app` on macOS)."""
    if ffmpeg_dir is not None:
        stage_ffmpeg(ffmpeg_dir)
    if sys.platform == "darwin" and not (STAGING_DIR / "clipflow.icns").is_file():
        build_macos_icns()

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(WORK_DIR),
    ]
    if clean:
        command.append("--clean")
    command.append(str(SPEC_FILE))

    env = dict(os.environ)
    env["CLIPFLOW_STAGE_FFMPEG"] = "1" if ffmpeg_dir is not None else "0"
    if sys.platform == "win32":
        # Let Inno compress across module boundaries and Windows compact the installed archive.
        env["PYINSTALLER_ZLIB_COMPRESSION_LEVEL"] = "0"
    env["CLIPFLOW_BUNDLE_ML"] = "1" if bundle_ml else "0"
    env["CLIPFLOW_BUNDLE_ONNX"] = "1" if bundle_onnx else "0"
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return DIST_DIR / ("ClipFlow.app" if sys.platform == "darwin" else "ClipFlow")


def bundle_executables_dir(bundle: Path) -> Path:
    """Return the directory holding the Live, CLI and MCP launchers."""
    if sys.platform == "darwin" and bundle.suffix == ".app":
        return bundle / "Contents" / "MacOS"
    return bundle


def verify_bundle(bundle: Path) -> None:
    """Smoke-test frozen launchers from a separate working directory."""
    exe_dir = bundle_executables_dir(bundle.resolve())
    suffix = _exe_suffix()
    cli = exe_dir / f"clipflow{suffix}"
    mcp = exe_dir / f"clipflow-mcp{suffix}"
    gui = exe_dir / ("ClipFlowLive" if sys.platform in ("win32", "darwin") else "ClipFlow")
    gui = gui.with_suffix(suffix)
    for binary in (gui, cli, mcp):
        if not binary.is_file():
            raise FileNotFoundError(f"Missing built executable: {binary}")

    run_dir = STAGING_DIR / "verify-cwd"
    run_dir.mkdir(parents=True, exist_ok=True)
    internal = exe_dir.parent / "Frameworks" if exe_dir.name == "MacOS" else exe_dir / "_internal"
    archive = internal / "clipflow.pyz"
    if not archive.is_file():
        raise FileNotFoundError(f"Missing shared Python archive: {archive}")
    subprocess.run([str(gui), "--check"], cwd=run_dir, check=True, timeout=60)
    for command in ([str(cli), "--help"], [str(cli), "live", "--check"], [str(mcp), "--help"]):
        subprocess.run(command, cwd=run_dir, check=True)


def _windows_stored_bytes(bundle: Path, files: dict[Path, int]) -> int:
    """Sum Windows compressed file sizes, excluding filesystem metadata."""
    import ctypes

    compressed_size = ctypes.WinDLL("kernel32", use_last_error=True).GetCompressedFileSizeW
    compressed_size.argtypes = (ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32))
    compressed_size.restype = ctypes.c_uint32
    high = ctypes.c_uint32()
    total = 0
    for relative in files:
        ctypes.set_last_error(0)
        low = compressed_size(str(bundle / relative), ctypes.byref(high))
        if low == 0xFFFFFFFF and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        total += (high.value << 32) | low
    return total


def report_size(bundle: Path) -> None:
    """Report logical sizes, Windows stored bytes and sibling installers."""
    files = {}
    groups: Counter[str] = Counter()
    for path in bundle.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(bundle)
        size = path.stat().st_size
        files[relative] = size
        parts = relative.parts
        if parts[:2] in (("Contents", "Frameworks"), ("Contents", "Resources")):
            group = parts[2]
        elif parts[0] == "_internal" and len(parts) > 2:
            group = parts[1]
        else:
            group = parts[0]
        groups[group] += size
    if not files:
        raise FileNotFoundError(f"No bundle files in {bundle}")

    print(f"## {bundle.name} size ({len(files):,} files)")
    print(f"\nUnpacked: **{groups.total() / 1e6:,.2f} MB**\n")
    if sys.platform == "win32":
        stored = _windows_stored_bytes(bundle, files)
        print(f"Stored file data (Windows): **{stored / 1e6:,.2f} MB**\n")
    for path in sorted((bundle.parent / "installers").glob("*")):
        if path.is_file():
            print(f"- `{path.name}` {path.stat().st_size / 1e6:,.3f} MB")
    for title, entries in (
        ("Largest components", groups.most_common(15)),
        ("Largest files", sorted(files.items(), key=lambda item: -item[1])[:15]),
    ):
        print(f"\n### {title}\n")
        for name, size in entries:
            print(f"- `{name}` {size / 1e6:,.2f} MB")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build and verify ClipFlow product bundles.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("version", help="Print the version from pyproject.toml.")
    size = subparsers.add_parser("size", help="Measure an unpacked bundle and its installers.")
    size.add_argument(
        "--bundle", type=Path, default=DIST_DIR / ("ClipFlow.app" if sys.platform == "darwin" else "ClipFlow")
    )
    subparsers.add_parser("icon-macos", help="Generate clipflow.icns on macOS.")

    app = subparsers.add_parser("app", help="Freeze ClipFlow with PyInstaller.")
    app.add_argument("--ffmpeg-dir", type=Path, help="Folder containing ffmpeg and ffprobe to bundle.")
    app.add_argument("--bundle-ml", action="store_true", help="Include PyTorch and heavy ML packages.")
    app.add_argument("--no-onnx", action="store_true", help="Exclude onnxruntime even if installed.")
    app.add_argument("--clean", action="store_true", help="Clear PyInstaller's cache before building.")

    verify = subparsers.add_parser("verify", help="Run smoke checks on a built bundle.")
    verify.add_argument(
        "--bundle",
        type=Path,
        default=DIST_DIR / ("ClipFlow.app" if sys.platform == "darwin" else "ClipFlow"),
        help="Path to dist/ClipFlow or dist/ClipFlow.app.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "version":
        print(read_version())
        return 0
    if args.command == "size":
        report_size(args.bundle)
        return 0
    if args.command == "icon-macos":
        print(build_macos_icns())
        return 0
    if args.command == "app":
        bundle = build_app(
            ffmpeg_dir=args.ffmpeg_dir,
            bundle_ml=args.bundle_ml,
            bundle_onnx=not args.no_onnx,
            clean=args.clean,
        )
        print(bundle)
        return 0
    if args.command == "verify":
        verify_bundle(args.bundle)
        print(f"Verified {args.bundle}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
