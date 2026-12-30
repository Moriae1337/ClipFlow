"""Pinned, optional super-resolution weights in the shared ClipFlow model store."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

from clipflow.core.files import StagingDirectory
from clipflow.core.paths import model_directory
from clipflow.picture.rendering.enhance.onnx_picture import files

_RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
WEIGHTS = {
    "general": (
        _RELEASE + "realesr-general-x4v3.pth",
        4885111,
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "anime": (
        _RELEASE + "realesr-animevideov3.pth",
        2504012,
        "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
    ),
    "realbasicvsr": (
        "https://download.openmmlab.com/mmediting/restorers/real_basicvsr/realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth",
        148239017,
        "52f77c2c835aaa3fe675b3959b2f85010a6c6f63f77f7e279394646e55a4e376",
    ),
}
MODELS = {
    "lanczos": "Lanczos",
    "general": "Real-ESRGAN General x4v3",
    "anime": "AnimeVideo v3",
    "realbasicvsr": "RealBasicVSR",
}


def model_folder():
    """Return the folder of the enlarging models' weights and exports."""
    return model_directory(os.getenv("CLIPFLOW_ENHANCEMENT_DIR"), Path(".clipflow-models/enhancement"))


def _path(key):
    return model_folder() / (key + ".pth")


def enhancement_installed(key: str) -> bool:
    """Check one model for a complete ONNX export or expected PyTorch file size."""
    if key not in WEIGHTS:
        return key == "lanczos"
    if all(path.is_file() for path in files(key, model_folder())):
        return True
    path = _path(key)
    return path.is_file() and path.stat().st_size == WEIGHTS[key][1]


def verified_weights(key, fetch=False, *, read_response=None):
    """Read only pinned weights, optionally retrieving missing files."""
    url, size, digest = WEIGHTS[key]
    target = _path(key)
    missing = not target.is_file()
    if missing:
        if not fetch:
            raise FileNotFoundError(f"Install {key} first or explicitly enable download.")
        with urlopen(url, timeout=60) as response:
            data = read_response(response, size) if read_response else response.read(size + 1)
    else:
        with target.open("rb") as f:
            data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid {key} weights. Check {target}.")
    if missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        with StagingDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes(data)
            os.replace(staged, target)
    return data
