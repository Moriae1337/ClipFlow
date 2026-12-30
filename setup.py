"""Preserve skill directories in both the wheel and the desktop build."""

from pathlib import Path


def project_files(root: Path) -> list[str]:
    """List project resources relative to the checkout, excluding local client settings."""
    return ["INDEX.md", *sorted(
        path.relative_to(root).as_posix()
        for client in (".agents", ".claude")
        for pattern in ("SKILL.md", "references/*.md")
        for path in (root / client / "skills").glob(f"clipflow-*/{pattern}")
        if path.is_file()
    )]


if __name__ == "__main__":
    from setuptools import setup

    folders = {}
    for name in project_files(Path(__file__).resolve().parent):
        destination = (Path("share/clipflow") / name).parent.as_posix()
        folders.setdefault(destination, []).append(name)
    setup(data_files=list(folders.items()))
