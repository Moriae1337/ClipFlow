import hashlib

import pytest


@pytest.fixture(autouse=True)
def pytorch_downloads(monkeypatch):
    """Exercise the original weight formats independently of installed runtimes."""
    from clipflow.setup import models

    monkeypatch.setattr(models, "find_spec", lambda name: object() if name == "torch" else None)
    monkeypatch.setattr(models.onnx_models, "published", lambda: False)
    monkeypatch.setattr(models.onnx_models, "report", lambda profile, workspace: None)


def test_clap_fetch_publishes_only_verified_files(tmp_path, monkeypatch):
    from clipflow.setup import pytorch_models
    from clipflow.setup.models import prepare_model

    target = tmp_path / "clap"
    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(target))
    name = "pytorch_model.bin"
    monkeypatch.setattr(pytorch_models, "CLAP_FILES", {name: hashlib.sha256(b"ok").hexdigest()})
    payloads = iter([b"bad", b"ok"])

    def download(folder):
        folder.mkdir()
        (folder / name).write_bytes(next(payloads))
        (folder / ".cache").mkdir()

    monkeypatch.setattr(pytorch_models, "_download_clap", download)
    assert prepare_model("clap")["status"] == "missing"
    assert prepare_model("clap", fetch=True)["invalid_files"] == [name]
    assert not target.exists()
    assert prepare_model("clap", fetch=True)["cache_hit"] is False
    assert list(target.iterdir()) == [target / name]
    assert prepare_model("clap", fetch=True)["cache_hit"] is True
    (target / name).write_bytes(b"custom")
    assert prepare_model("clap", fetch=True)["existing_target_preserved"]
    assert (target / name).read_bytes() == b"custom"
