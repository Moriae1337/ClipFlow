"""Convert only the verified Google FILM v1 archive to ClipFlow's NPZ layout."""

import hashlib
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from clipflow.rendering.interpolation import _weights

_URL = "https://www.kaggle.com/api/v1/models/google/film/tensorFlow2/film/1/download"
_ARCHIVE_SIZE = 128259939
_ARCHIVE_SHA = "f1d044762913d2dba32a927c12b8b03384c04efe9bc9dd4cf6cbc13f98c3ded2"
_NPZ_SIZE = 137766022
_NPZ_SHA = "ed0841daa7060bafde5024ffca8caacdb5133fa977bca032ff25cff212b9cb5b"

# FILM v1 stores each square convolution kernel (side, inputs, outputs)
# immediately before its bias vector. Only this archive has been verified.
_LAYERS = (
    (3, 3, 64),
    (3, 64, 64),
    (3, 64, 128),
    (3, 128, 128),
    (3, 128, 256),
    (3, 256, 256),
    (3, 256, 512),
    (3, 512, 512),
    (3, 128, 32),
    (3, 32, 32),
    (3, 32, 32),
    (1, 32, 16),
    (1, 16, 2),
    (3, 384, 64),
    (3, 64, 64),
    (3, 64, 64),
    (1, 64, 32),
    (1, 32, 2),
    (3, 896, 128),
    (3, 128, 128),
    (3, 128, 128),
    (1, 128, 64),
    (1, 64, 2),
    (3, 1920, 256),
    (3, 256, 256),
    (3, 256, 256),
    (1, 256, 128),
    (1, 128, 2),
    (2, 128, 64),
    (3, 202, 64),
    (3, 64, 64),
    (2, 256, 128),
    (3, 522, 128),
    (3, 128, 128),
    (2, 512, 256),
    (3, 1162, 256),
    (3, 256, 256),
    (2, 1930, 512),
    (3, 2442, 512),
    (3, 512, 512),
    (1, 64, 3),
)


def _download(path: Path) -> bool:
    digest = hashlib.sha256()
    with urlopen(_URL, timeout=60) as response, path.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            if output.tell() + len(chunk) > _ARCHIVE_SIZE:
                return False
            digest.update(chunk)
            output.write(chunk)
        return output.tell() == _ARCHIVE_SIZE and digest.hexdigest() == _ARCHIVE_SHA


def _convert(archive: Path, output: Path) -> None:
    """Read the numeric prefix only, ignoring TensorFlow object metadata."""
    arrays = {}
    with tarfile.open(archive, "r:gz") as bundle:
        stream = bundle.extractfile("variables/variables.data-00000-of-00001")
        if stream is None:
            raise ValueError("Missing FILM variables")
        with stream:
            for side, inputs, outputs in _LAYERS:
                for shape in ((side, side, inputs, outputs), (outputs,)):
                    raw = stream.read(int(np.prod(shape)) * 4)
                    arrays[str(len(arrays))] = np.frombuffer(raw, dtype="<f4").reshape(shape)
    np.savez(output, **arrays)


def _verified(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size != _NPZ_SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == _NPZ_SHA


def prepare_film(*, fetch: bool) -> dict:
    """Verify or install FILM v1 without replacing local files."""
    target = _weights("film")
    report = {"profile": "film", "revision": "google/film/tensorFlow2/film/1"}
    if target.is_symlink():
        return dict(report, status="invalid_path")
    if target.exists():
        if not _verified(target):
            return dict(report, status="invalid", invalid_files=[target.name])
        return dict(report, status="present", weight_bytes=_NPZ_SIZE, cache_hit=True)
    if not fetch:
        return dict(report, status="missing", missing_files=[target.name])

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "film.tar.gz"
        if not _download(archive):
            return dict(report, status="error", error="archive_checksum_mismatch")
        staged = Path(tmp) / target.name
        _convert(archive, staged)
        if not _verified(staged):
            return dict(report, status="error", error="npz_checksum_mismatch")
        os.link(staged, target)
    return dict(report, status="present", weight_bytes=_NPZ_SIZE, cache_hit=False)
