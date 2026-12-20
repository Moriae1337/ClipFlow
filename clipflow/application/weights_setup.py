"""Download pinned model files the player offers: SAM 2.1 tiny, BandIt Plus and Demucs."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Optional
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from clipflow.application import download_status
from clipflow.infrastructure.model_paths import model_directory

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
    # htdemucs, as listed in demucs/remote/files.txt; Demucs loads it from torch's hub cache, and its name
    # carries the first digits of the same SHA-256.
    "demucs": (None, None, "955717e8-8726e21a.th",
               "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th", 84141911,
               "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"),
}
DEMUCS_FILE = FILES["demucs"][2]


def target(name: str) -> Path:
    setting, legacy, filename = FILES[name][:3]
    if setting is None:
        return _hub_dir() / "checkpoints" / filename
    return model_directory(os.environ.get(setting) or None, legacy) / filename


def _stream(url: str, size: int, sha256: str, out: Path, opener: Callable = urlopen) -> Optional[str]:
    """Write the file and return an error word, or None when size and hash match."""
    digest, written = hashlib.sha256(), 0
    with opener(Request(url, headers={"User-Agent": "ClipFlow model setup"}), timeout=60) as response, \
            out.open("wb") as stream:
        while chunk := response.read(1 << 20):
            written += len(chunk)
            if written > size:
                return "too_large"
            digest.update(chunk)
            stream.write(chunk)
            download_status.progress(written, size)
    if written != size:
        return "incomplete"
    return None if digest.hexdigest() == sha256 else "checksum_mismatch"


def prepare_file(name: str, *, fetch: bool, opener: Callable = urlopen) -> dict:
    """Check one pinned file, or download it next to its target and publish it without overwriting.

    :returns: ``status`` present, missing, invalid, invalid_path or error, like the other model reports.
    """
    url, size, sha256 = FILES[name][3:]
    path = target(name)
    report = {"profile": name, "file": path.name}
    if path.is_symlink():
        return dict(report, status="invalid_path")
    if path.exists():
        if not path.is_file() or path.stat().st_size != size:
            return dict(report, status="invalid", invalid_files=[path.name])
        return dict(report, status="present", weight_bytes=size, cache_hit=True)
    if not fetch:
        return dict(report, status="missing", missing_files=[path.name])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        try:
            error = _stream(url, size, sha256, staged, opener)
        except HTTPError as exc:
            exc.close()
            return dict(report, status="error", http_status=exc.code)
        except OSError:
            return dict(report, status="error", error="network")
        if error:
            return dict(report, status="error", error=error)
        os.link(staged, path)  # Fails instead of replacing a file that appeared meanwhile.
    return dict(report, status="present", weight_bytes=size, cache_hit=False)


def _hub_dir() -> Path:
    """Torch's default hub folder, found without importing torch so status checks stay light."""
    home = os.getenv("TORCH_HOME") or os.path.join(os.getenv("XDG_CACHE_HOME") or "~/.cache", "torch")
    return Path(home).expanduser() / "hub"


def prepare_demucs(*, fetch: bool) -> dict:
    """Check or download Demucs's htdemucs weights into torch's hub cache, where Demucs looks for them."""
    return prepare_file("demucs", fetch=fetch)
