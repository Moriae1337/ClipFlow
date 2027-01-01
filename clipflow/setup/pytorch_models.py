"""Check or download the original PyTorch weights, which ClipFlow uses where PyTorch is installed."""

import tarfile
import zlib
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.request import Request, urlopen

import numpy as np

from clipflow.core.files import StagingDirectory, file_digest, publish_new
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.enhance.interpolation import weights_file
from clipflow.setup import downloads, settings
from clipflow.sound.search.clap import model_directory as clap_directory

# name: (folder setting, file name, official URL, bytes, SHA-256)
FILES = {
    "sam": ("CLIPFLOW_SAM_DIR", "tiny.pt",
            "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt", 156008466,
            "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
    "bandit": ("CLIPFLOW_BANDIT_DIR", "model_bandit_plus_dnr_sdr_11.47.chpt",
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

CLAP_REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
CLAP_FILES = {
    "config.json": "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288",
    "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
    "preprocessor_config.json": "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753",
    "pytorch_model.bin": "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb",
    "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
    "tokenizer.json": "77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729",
    "tokenizer_config.json": "377f91458f7729a4574a84c77bdce67dbc3c58c1a345a29bbf8c4eb1307948a3",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
}


def target(name: str) -> Path:
    """Return where one pinned model file belongs on this computer."""
    setting, filename = FILES[name][:2]
    return settings.model_folder(setting) / filename


def _install(report: dict, path: Path, size: int, valid: Callable[[Path], bool],
             build: Callable[[Path], Optional[str]], *, fetch: bool) -> dict:
    """Check one model file, or build it next to its target and publish it without overwriting.

    Args:
        report: Fields every result starts with.
        path: Where the file belongs.
        size: Expected bytes.
        valid: Tells whether a file of the right size is the pinned one.
        build: Writes the staged file and returns an error word, or `None` when it succeeded.
        fetch: Build a missing file.

    Returns:
        `report` with `status` present, missing, invalid, invalid_path or error.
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
        except OSError as exc:
            return dict(report, status="error", **downloads.failure(exc))
        if error is None and not verified(staged):
            error = "checksum_mismatch"
        if error:
            return dict(report, status="error", error=error)
        publish_new(staged, path)  # Fails instead of replacing a file that appeared meanwhile.
    return dict(report, status="present", weight_bytes=size, cache_hit=False)


def prepare_file(name: str, *, fetch: bool, opener: Optional[Callable] = None) -> dict:
    """Check or download one file of `FILES`.

    A present file is checked by size only, a download also by hash.
    """
    url, size, sha256 = FILES[name][2:]
    path = target(name)
    return _install(dict(profile=name, file=path.name), path, size, lambda file: True,
                    lambda staged: downloads.stream(url, size, sha256, staged, opener), fetch=fetch)


def _fetch_rife(staged: Path) -> Optional[str]:
    """Read and unpack only the model's bytes of the release archive.

    Returns:
        An error word, or `None` when the staged file was written.
    """
    first, last, whole = RIFE_RANGE
    span = f"bytes={first}-{last}"
    request = Request(RIFE_URL, headers={"Range": span, "Accept-Encoding": "identity"})
    length = last - first + 1
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{whole}":
            return "range_unavailable"
        data = downloads.read_bounded(response, length)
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
    """Convert the TensorFlow weights to NumPy arrays, reading only the numeric prefix.

    Raises:
        ValueError: The archive has no variables.
    """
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
    error = downloads.stream(FILM_URL, *FILM_ARCHIVE, archive)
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


def _check_clap(folder: Path) -> dict:
    """Compare the files of a CLAP folder with the pinned hashes."""
    report = {"profile": "clap", "revision": CLAP_REVISION}
    if folder.exists() and not folder.is_dir():
        return dict(report, status="invalid_path")
    missing, invalid = [], []
    for name, expected in CLAP_FILES.items():
        path = folder / name
        if path.is_symlink() or path.resolve().parent != folder:
            invalid.append(name)
        elif not path.is_file():
            missing.append(name)
        elif file_digest(path) != expected:
            invalid.append(name)
    if folder.is_dir():
        for path in folder.iterdir():
            if path.name not in CLAP_FILES and (path.is_symlink() or path.suffix in {".bin", ".safetensors"}):
                invalid.append(path.name)
    if invalid or missing:
        return dict(
            report,
            status="invalid" if invalid else "missing",
            missing_files=missing,
            invalid_files=sorted(invalid),
        )
    return dict(report, status="present", weight_bytes=(folder / "pytorch_model.bin").stat().st_size)


def _download_clap(folder: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        "laion/clap-htsat-unfused", revision=CLAP_REVISION, local_dir=folder, allow_patterns=list(CLAP_FILES)
    )


def prepare_clap(*, fetch: bool, workspace: Optional[Workspace] = None) -> dict:
    """Check or download CLAP in the folder used by sound search.

    An existing folder is never changed. A download is published only when every file matches.

    Raises:
        FileExistsError: The folder appeared during the download.
    """
    try:
        target = clap_directory(workspace if workspace is not None else Workspace(Path.cwd()))
    except ValueError:
        return {"profile": "clap", "status": "invalid_path", "setting": "CLIPFLOW_CLAP_DIR"}
    if target.exists() or not fetch:
        result = _check_clap(target)
        if result["status"] == "present":
            result["cache_hit"] = True
        elif target.exists():
            result["existing_target_preserved"] = True
        return result

    target.parent.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(dir=target.parent, prefix=".clap-") as tmp:
        download = Path(tmp) / "download"
        _download_clap(download)
        result = _check_clap(download)
        if result["status"] != "present":
            return result
        # Keep Hub metadata out of the model directory.
        ready = Path(tmp) / "ready"
        ready.mkdir()
        for name in CLAP_FILES:
            (download / name).rename(ready / name)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        ready.rename(target)
    return dict(result, cache_hit=False)


def prepare_weights(profile: str, *, fetch: bool, workspace: Optional[Workspace] = None) -> dict:
    """Check the weights of one model, or download them when `fetch` is set.

    Raises:
        ValueError: The model is unknown.
    """
    if profile == "clap":
        return prepare_clap(fetch=fetch, workspace=workspace)
    if profile in ("rife", "film"):
        return prepare_interpolation(profile, fetch=fetch)
    if profile in ("sam", "bandit"):
        return prepare_file(profile, fetch=fetch)
    if profile.startswith("upscale_"):
        from clipflow.picture.rendering.enhance.enhancement import (
            WEIGHTS,
            enhancement_installed,
            verified_weights,
        )
        key = profile.removeprefix("upscale_")
        report = {"profile": profile, "file": f"{key}.pth"}
        if enhancement_installed(key):
            return dict(report, status="present", weight_bytes=WEIGHTS[key][1], cache_hit=True)
        if not fetch:
            return dict(report, status="missing", missing_files=[f"{key}.pth"])
        try:
            verified_weights(key, fetch=True, read_response=downloads.read_bounded)
        except ValueError:
            return dict(report, status="error", error="checksum_mismatch")
        except OSError as exc:
            return dict(report, status="error", **downloads.failure(exc))
        return dict(report, status="present", weight_bytes=WEIGHTS[key][1], cache_hit=False)
    raise ValueError(f"Unknown model: {profile}.")
