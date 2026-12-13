"""Install a verified CLAP snapshot without replacing an existing model."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from clipflow.application.editing.sound_search import model_directory
from clipflow.application.mcp.workspace import Workspace

REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
SHA256 = {
    "config.json": "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288",
    "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
    "preprocessor_config.json": "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753",
    "pytorch_model.bin": "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb",
    "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
    "tokenizer.json": "77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729",
    "tokenizer_config.json": "377f91458f7729a4574a84c77bdce67dbc3c58c1a345a29bbf8c4eb1307948a3",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
}


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check(folder: Path) -> dict:
    report = {"profile": "clap", "revision": REVISION}
    if folder.exists() and not folder.is_dir():
        return dict(report, status="invalid_path")
    missing, invalid = [], []
    for name, expected in SHA256.items():
        path = folder / name
        if path.is_symlink() or path.resolve().parent != folder:
            invalid.append(name)
        elif not path.is_file():
            missing.append(name)
        elif _digest(path) != expected:
            invalid.append(name)
    if folder.is_dir():
        for path in folder.iterdir():
            if path.name not in SHA256 and (path.is_symlink() or path.suffix in {".bin", ".safetensors"}):
                invalid.append(path.name)
    if invalid or missing:
        return dict(
            report,
            status="invalid" if invalid else "missing",
            missing_files=missing,
            invalid_files=sorted(invalid),
        )
    return dict(report, status="present", weight_bytes=(folder / "pytorch_model.bin").stat().st_size)


def _download(folder: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        "laion/clap-htsat-unfused", revision=REVISION, local_dir=folder, allow_patterns=list(SHA256)
    )


def prepare_clap(*, fetch: bool, workspace=None) -> dict:
    """Publish verified files together in the directory used by sound search."""
    try:
        target = model_directory(workspace if workspace is not None else Workspace(Path.cwd()))
    except ValueError:
        return {"profile": "clap", "status": "invalid_path", "setting": "CLIPFLOW_CLAP_DIR"}
    if target.exists() or not fetch:
        result = _check(target)
        if result["status"] == "present":
            result["cache_hit"] = True
        elif target.exists():
            result["existing_target_preserved"] = True
        return result

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".clap-") as tmp:
        download = Path(tmp) / "download"
        _download(download)
        result = _check(download)
        if result["status"] != "present":
            return result
        # Keep Hub metadata out of the model directory.
        ready = Path(tmp) / "ready"
        ready.mkdir()
        for name in SHA256:
            (download / name).rename(ready / name)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        ready.rename(target)
    return dict(result, cache_hit=False)
