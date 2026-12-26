"""Download pinned model files and verify them: SAM 2.1, BandIt Plus, RIFE 4.6 and FILM v1."""

import hashlib
import os
import tarfile
import zlib
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from clipflow.core.files import StagingDirectory, file_digest, publish_new
from clipflow.core.paths import model_directory
from clipflow.picture.rendering.enhance.interpolation import weights_file
from clipflow.setup import downloads as download_status

# name: (folder setting, legacy folder, file name, official URL, bytes, SHA-256)
FILES = {
    "sam": ("CLIPFLOW_SAM_DIR", Path(".clipflow-models/segmentation"), "tiny.pt",
            "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt", 156008466,
            "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
    "bandit": ("CLIPFLOW_BANDIT_DIR", Path(__file__).resolve().parents[2] / ".clipflow-models" / "bandit",
               "model_bandit_plus_dnr_sdr_11.47.chpt",
               "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v.1.0.3/"
               "model_bandit_plus_dnr_sdr_11.47.chpt", 148891175,
               "c48284779f7d1258a6527d3aaa18a532d45c1f506e2dcc25d5ab179a8c5e2573"),
}

RIFE_URL = "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip"
# Only the raw DEFLATE payload of rife-v4.6/flownet.bin is read from the 432 MB release: first and last byte, whole size.
RIFE_RANGE = 421544908, 431436515, 431540241
RIFE_FILE = 10614320, "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"

FILM_URL = "https://www.kaggle.com/api/v1/models/google/film/tensorFlow2/film/1/download"
FILM_ARCHIVE = 128259939, "f1d044762913d2dba32a927c12b8b03384c04efe9bc9dd4cf6cbc13f98c3ded2"
FILM_FILE = 137766022, "ed0841daa7060bafde5024ffca8caacdb5133fa977bca032ff25cff212b9cb5b"
# FILM v1 stores each square convolution kernel (side, inputs, outputs)
# immediately before its bias vector. Only this archive has been verified.
FILM_LAYERS = (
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


def target(name: str) -> Path:
    """Return where one pinned model file belongs on this computer."""
    setting, legacy, filename = FILES[name][:3]
    return model_directory(os.environ.get(setting) or None, legacy) / filename


def stream(url: str, size: int, sha256: str, out: Path, opener: Optional[Callable] = None, *,
           done: int = 0, total: Optional[int] = None) -> Optional[str]:
    """Write the file and return an error word, or None when size and hash match.

    Args:
        done: Bytes of earlier files in the same download, for its progress.
        total: Bytes of the whole download, `size` by default.
    """
    digest, written = hashlib.sha256(), 0
    with (opener or urlopen)(Request(url, headers={"User-Agent": "ClipFlow model setup"}), timeout=60) as response, \
            out.open("wb") as stream:
        while chunk := response.read(1 << 20):
            written += len(chunk)
            if written > size:
                return "too_large"
            digest.update(chunk)
            stream.write(chunk)
            download_status.progress(done + written, total or size)
    if written != size:
        return "incomplete"
    return None if digest.hexdigest() == sha256 else "checksum_mismatch"


def _install(report: dict, path: Path, size: int, valid: Callable[[Path], bool],
             build: Callable[[Path], Optional[str]], *, fetch: bool) -> dict:
    """Check one model file, or build it next to its target and publish it without overwriting.

    Args:
        valid: Tells whether a file of the right size is the pinned one.
        build: Writes the staged file and returns an error word, or `None` when it succeeded.

    Returns:
        `report` with `status` present, missing, invalid, invalid_path or error, like the other model reports.
    """
    def verified(file):
        return file.is_file() and file.stat().st_size == size and valid(file)

    if path.is_symlink():
        return dict(report, status="invalid_path")
    if path.exists():
        if not verified(path):
            return dict(report, status="invalid", invalid_files=[path.name])
        return dict(report, status="present", weight_bytes=size, cache_hit=True)
    if not fetch:
        return dict(report, status="missing", missing_files=[path.name])
    path.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        try:
            error = build(staged)
        except HTTPError as exc:
            exc.close()
            return dict(report, status="error", http_status=exc.code)
        except OSError:
            return dict(report, status="error", error="network")
        if error is None and not verified(staged):
            error = "checksum_mismatch"
        if error:
            return dict(report, status="error", error=error)
        publish_new(staged, path)  # Fails instead of replacing a file that appeared meanwhile.
    return dict(report, status="present", weight_bytes=size, cache_hit=False)


def prepare_file(name: str, *, fetch: bool, opener: Optional[Callable] = None) -> dict:
    """Check or download one file of `FILES`; a present file is checked by size, a download also by hash."""
    url, size, sha256 = FILES[name][3:]
    path = target(name)
    return _install(dict(profile=name, file=path.name), path, size, lambda file: True,
                    lambda staged: stream(url, size, sha256, staged, opener), fetch=fetch)


def _fetch_rife(staged: Path) -> Optional[str]:
    """Read and unpack only the model's bytes of the release archive."""
    first, last, whole = RIFE_RANGE
    span = f"bytes={first}-{last}"
    request = Request(RIFE_URL, headers={"Range": span, "Accept-Encoding": "identity"})
    length = last - first + 1
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{whole}":
            return "range_unavailable"
        data = download_status.read_bounded(response, length)
    decoder = zlib.decompressobj(-15)
    try:
        weights = decoder.decompress(data, RIFE_FILE[0] + 1)
    except zlib.error:
        return "invalid_payload"
    if len(data) != length or not decoder.eof or decoder.unused_data:
        return "invalid_payload"
    staged.write_bytes(weights)
    return None


def _convert_film(archive: Path, output: Path) -> None:
    """Read the numeric prefix only, ignoring TensorFlow object metadata."""
    arrays: dict[str, Any] = {}
    with tarfile.open(archive, "r:gz") as bundle:
        stream = bundle.extractfile("variables/variables.data-00000-of-00001")
        if stream is None:
            raise ValueError("Missing FILM variables")
        with stream:
            for side, inputs, outputs in FILM_LAYERS:
                for shape in ((side, side, inputs, outputs), (outputs,)):
                    raw = stream.read(int(np.prod(shape)) * 4)
                    arrays[str(len(arrays))] = np.frombuffer(raw, dtype="<f4").reshape(shape)
    np.savez(output, **arrays)


def _fetch_film(staged: Path) -> Optional[str]:
    archive = staged.with_name("film.tar.gz")
    error = stream(FILM_URL, *FILM_ARCHIVE, archive)
    if error is None:
        _convert_film(archive, staged)
    return error


def prepare_interpolation(name: str, *, fetch: bool) -> dict:
    """Verify or install the weights of `rife` or `film`."""
    revision, (size, sha256), build = {
        "rife": ("20221029", RIFE_FILE, _fetch_rife),
        "film": ("google/film/tensorFlow2/film/1", FILM_FILE, _fetch_film),
    }[name]
    return _install(dict(profile=name, revision=revision), weights_file(name), size,
                    lambda file: file_digest(file) == sha256, build, fetch=fetch)
