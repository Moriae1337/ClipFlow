"""Save transparent movies as overlay packages and publish them to the Library."""

import json
import re
import shutil
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.files import StagingDirectory, digest_json, direct, file_digest
from clipflow.core.project_folder import save_location
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.custom_library import Tag
from clipflow.picture.overlays.blending import BlendMode

_MOVIE = "graphic.mov"


class _Labels(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=400)
    tags: list[Tag] = Field(max_length=16)
    blend_mode: BlendMode


def _validate_slug(slug: str) -> None:
    if not re.fullmatch("[a-z0-9][a-z0-9_-]{0,59}", slug) or re.fullmatch(
        "con|prn|aux|nul|(?:com|lpt)[1-9]", slug
    ):
        raise ValueError("Use a portable lowercase overlay slug")


def _folder(ws: Workspace, slug: str, personal: bool) -> tuple[Path, str]:
    """Create the folder of one overlay and return it with its library prefix."""
    root, prefix = save_location(ws.root, "overlays", personal)
    folder = direct(root / "custom" / slug)
    folder.mkdir(exist_ok=True, parents=True)
    return folder, prefix


def _read(path: Path) -> bytes:
    if not direct(path).is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("Expected a package file up to 1 MiB")
    return path.read_bytes()


def _package(folder: Path, movie: str) -> tuple[str, str, list[str]]:
    """Validate a revision and return its title, identity and allowed files."""
    if movie == "clip.mp4":
        record = json.loads(_read(folder / "source.json"))
        key, quality = folder.name.split("-")
        if (not key.isdecimal() or quality not in {"tiny", "small", "medium", "large"}
                or record["asset_id"] != f"pixabay:{key}" or record["quality"] != quality
                or not isinstance(record.get("display_title"), str) or not record["display_title"].strip()
                or record["sha256"] != file_digest(direct(folder / movie))):
            raise ValueError("Invalid Pixabay package")
        return record["display_title"], digest_json(record), [movie, "source.json"]
    _validate_slug(folder.parent.name)
    labels = _Labels.model_validate_json(_read(folder / (movie + ".json")))
    identity = file_digest(direct(folder / movie))
    if identity[:24] != folder.name:
        raise ValueError("Overlay media checksum mismatch")
    return labels.title, digest_json([identity, labels.model_dump(mode="json")]), [movie, movie + ".json"]


def project_overlay(ws: Workspace, relative: Path, *, publish_revision: Optional[str] = None) -> tuple[str, str]:
    """Return the title and identity of a project package, and copy it to the Library when `publish_revision` matches."""
    root, _ = save_location(ws.root, "overlays")
    if (relative.is_absolute() or ".." in relative.parts
            or not re.fullmatch(r"pixabay/\d+-[a-z]+/clip\.mp4|custom/[\w-]+/[a-f0-9]{24}/graphic\.mov",
                                relative.as_posix())):
        raise ValueError("Expected a project overlay package")
    folder = direct(root / relative.parent)
    target = direct(save_location(ws.root, "overlays", True)[0] / relative.parent)
    if target.exists():
        raise FileExistsError("Overlay revision already in Library")
    title, identity, files = _package(folder, relative.name)
    if publish_revision is not None:
        if identity != publish_revision:
            raise ValueError("Overlay changed since review")
        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent, prefix=".overlay-stage-") as tmp:
            stage = Path(tmp) / folder.parent.name / folder.name
            stage.parent.mkdir()
            stage.mkdir()
            for name in files:
                shutil.copyfile(direct(folder / name), stage / name)
            if _package(stage, relative.name)[1] != identity:
                raise ValueError("Overlay changed during publication")
            stage.rename(target)
    return title, identity


def _check_overlay(movie: Path) -> None:
    """Require a visible image and some transparency anywhere in the movie."""
    import av

    visible = transparent = False
    with av.open(str(movie), format="mov") as container:
        if not container.streams.video:
            raise ValueError("Expected a video stream")
        for frame in container.decode(video=0):
            alpha = frame.to_ndarray(format="rgba")[:, :, 3]
            visible |= bool(alpha.max())
            transparent |= alpha.min() < 255
    if not visible or not transparent:
        raise ValueError("Expected visible graphics with transparency")


def save_graphics_overlay(
    workspace: str | Path, slug: str, *, media: str, title: str, description: str,
    tags: list[str], blend_mode: BlendMode = "normal", personal: bool = False,
) -> str:
    """Save a transparent MOV as an overlay.

    Args:
        personal: Publish to the shared overlays even when the user chose a project folder.

    Returns:
        Catalog path. Repeated publication retains the original labels.
    """
    ws = Workspace(Path(workspace))
    _validate_slug(slug)
    labels = _Labels(title=title, description=description, tags=tags, blend_mode=blend_mode)
    movie = direct(ws.root / media)
    if not movie.is_relative_to(ws.root) or movie.suffix.lower() != ".mov" or not movie.is_file():
        raise ValueError("Expected a workspace MOV file")
    identity = file_digest(movie)
    folder, prefix = _folder(ws, slug, personal)
    target = direct(folder / identity[:24])
    if not target.exists():
        with StagingDirectory(dir=folder, prefix=".overlay-stage-") as tmp:
            stage = Path(tmp) / "revision"
            stage.mkdir()
            shutil.copyfile(movie, stage / _MOVIE)
            if file_digest(stage / _MOVIE) != identity:
                raise ValueError("Overlay changed during publication")
            _check_overlay(stage / _MOVIE)
            (stage / (_MOVIE + ".json")).write_text(labels.model_dump_json(indent=2), encoding="utf8")
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    _package(target, _MOVIE)
    return f"{prefix}/custom/{slug}/{target.name}/{_MOVIE}"
