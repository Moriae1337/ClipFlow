"""Select runtime files after PyInstaller resolves dependency destinations."""

from pathlib import Path, PurePosixPath

_BUILD_INPUTS = {".pyx", ".pxi", ".pxd", ".pyi", ".tp", ".h", ".cpp", ".c", ".lib", ".build", ".in"}
_RUNTIMES = {"msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"}


def _runtime_image(path: Path) -> bytes:
    """Compare the shipped PE image independently of its signing timestamp."""
    import pefile

    data = path.read_bytes()
    with pefile.PE(data=data, fast_load=True) as pe:
        cert = pe.OPTIONAL_HEADER.DATA_DIRECTORY[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_SECURITY"]]
        if not cert.Size or cert.VirtualAddress + cert.Size != len(data):
            return data
        checksum = pe.OPTIONAL_HEADER.get_field_absolute_offset("CheckSum")
        return data[:checksum] + data[checksum + 4 : cert.VirtualAddress]


def runtime_files(entries: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Keep a nested runtime DLL unless the final root copy has the same PE image."""
    roots = {
        name.lower(): Path(src)
        for name, src, kind in entries
        if name.lower() in _RUNTIMES and kind == "BINARY"
    }
    kept = []
    for entry in entries:
        name, src, kind = entry
        path = PurePosixPath(name.replace("\\", "/").lower())
        if (
            path.parent.as_posix() in {"pyside6/translations", "pyside6/qt/translations"}
            and path.suffix == ".qm"
        ):
            continue
        if path.parts[0] == "sklearn" and path.suffix in _BUILD_INPUTS:
            continue
        if path.parent.as_posix() == "cv2" and path.match("opencv_videoio_ffmpeg*.dll"):
            continue
        if kind == "BINARY" and path.parent.as_posix() in {"pyside6", "shiboken6"} and path.name in roots:
            if _runtime_image(Path(src)) == _runtime_image(roots[path.name]):
                continue
        kept.append(entry)
    return kept
