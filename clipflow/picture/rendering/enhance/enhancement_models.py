"""Pinned, optional super-resolution weights in the shared ClipFlow model store."""

import hashlib
import os
from importlib.util import find_spec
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
    "lanczos": (
        "Lanczos",
        "Fast CPU scaling. Keeps existing texture and compression noise. No model download.",
    ),
    "general": (
        "Real-ESRGAN General x4v3",
        "Try on live action, games and CGI. Sharper edges can shimmer or smooth skin.",
    ),
    "anime": (
        "AnimeVideo v3",
        "Fast neural scaling for drawings and flat colors. Can simplify facial features.",
    ),
    "realbasicvsr": (
        "RealBasicVSR",
        "Uses neighboring frames to restore compressed footage. Slowest. May invent texture or flicker at window boundaries.",
    ),
}


def model_folder():
    """Return the folder of the enlarging models' weights and exports."""
    return model_directory(os.getenv("CLIPFLOW_ENHANCEMENT_DIR"), Path(".clipflow-models/enhancement"))


def _path(key):
    return model_folder() / (key + ".pth")


def list_enhancement_models():
    """Describe choices and local file presence without loading Torch or downloading."""
    exported = {k: k != "lanczos" and all(path.is_file() for path in files(k, model_folder())) for k in MODELS}
    return [
        dict(
            id=k,
            name=n,
            description=s,
            bytes=WEIGHTS[k][1] if k in WEIGHTS else 0,
            installed=k == "lanczos" or exported[k] or (_path(k).is_file() and _path(k).stat().st_size == WEIGHTS[k][1]),
            runtime=k == "lanczos" or find_spec("onnxruntime" if exported[k] else "torch") is not None,
        )
        for k, (n, s) in MODELS.items()
    ]


def verified_weights(key, fetch=False):
    """Read only pinned weights, optionally retrieving missing files."""
    url, size, digest = WEIGHTS[key]
    target = _path(key)
    missing = not target.is_file()
    if missing:
        if not fetch:
            raise FileNotFoundError(f"Install {key} first or explicitly enable download.")
        from clipflow.setup import downloads as download_status

        with urlopen(url, timeout=60) as response:
            data = download_status.read_bounded(response, size)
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
