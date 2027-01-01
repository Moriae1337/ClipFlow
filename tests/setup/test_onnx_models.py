import hashlib
import io
from types import SimpleNamespace

import pytest

from clipflow.setup import onnx_models

DATA = {"interpolation/rife46.onnx": b"rife", "enhancement/realbasicvsr-flow.onnx": b"flow",
        "enhancement/realbasicvsr-clean.onnx": b"clean", "enhancement/anime.onnx": b"anime"}


@pytest.fixture
def source(monkeypatch, tmp_path):
    files = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in DATA.items()}
    catalog = dict(repository="someone/models", revision="abc", files=files)
    monkeypatch.setattr(onnx_models, "manifest", lambda: catalog)
    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path / "vfi"))
    monkeypatch.setenv("CLIPFLOW_ENHANCEMENT_DIR", str(tmp_path / "enhancement"))
    asked = []

    def opener(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(DATA[request.full_url.split("/abc/")[1]])

    return SimpleNamespace(catalog=catalog, opener=opener, asked=asked, root=tmp_path)


def test_download_publishes_every_file_once(source):
    assert not onnx_models.exported("upscale_realbasicvsr")
    report = onnx_models.fetch("upscale_realbasicvsr", opener=source.opener)
    assert report["status"] == "present" and report["weight_bytes"] == 9
    assert {path.name for path in onnx_models.exported("upscale_realbasicvsr")} == {
        "realbasicvsr-flow.onnx", "realbasicvsr-clean.onnx"}
    assert source.asked[0].startswith("https://huggingface.co/someone/models/resolve/abc/enhancement/")
    assert onnx_models.fetch("upscale_realbasicvsr", opener=source.opener)["cache_hit"]
    assert len(source.asked) == 2


def test_wrong_content_is_not_published(source):
    source.catalog["files"]["interpolation/rife46.onnx"]["sha256"] = "0" * 64
    assert onnx_models.fetch("rife", opener=source.opener)["error"] == "checksum_mismatch"
    assert not list((source.root / "vfi").iterdir())


def test_every_local_model_is_in_the_manifest():
    onnx_models.manifest.cache_clear()
    assert all(onnx_models._files(profile) for profile in onnx_models._PUBLISHED)
