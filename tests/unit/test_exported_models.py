"""Check downloads of the exported models, and when an installed PyTorch runs instead."""

import hashlib
import io
from types import SimpleNamespace

import pytest

from clipflow.core import onnx_runtime
from clipflow.setup import exported, models, settings

DATA = {"interpolation/rife46.onnx": b"rife", "enhancement/realbasicvsr-flow.onnx": b"flow",
        "enhancement/realbasicvsr-clean.onnx": b"clean", "enhancement/anime.onnx": b"anime"}


@pytest.fixture
def source(monkeypatch, tmp_path):
    files = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in DATA.items()}
    catalog = dict(repository="someone/models", revision="abc", files=files)
    monkeypatch.setattr(exported, "manifest", lambda: catalog)
    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path / "vfi"))
    monkeypatch.setenv("CLIPFLOW_ENHANCEMENT_DIR", str(tmp_path / "enhancement"))
    asked = []

    def opener(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(DATA[request.full_url.split("/abc/")[1]])

    return SimpleNamespace(catalog=catalog, opener=opener, asked=asked, root=tmp_path)


def test_download_publishes_every_file_once(source):
    assert not exported.exported("upscale_realbasicvsr")
    report = exported.fetch("upscale_realbasicvsr", opener=source.opener)
    assert report["status"] == "present" and report["weight_bytes"] == 9
    assert {path.name for path in exported.exported("upscale_realbasicvsr")} == {
        "realbasicvsr-flow.onnx", "realbasicvsr-clean.onnx"}
    assert source.asked[0].startswith("https://huggingface.co/someone/models/resolve/abc/enhancement/")
    assert exported.fetch("upscale_realbasicvsr", opener=source.opener)["cache_hit"]
    assert len(source.asked) == 2


def test_wrong_content_is_not_published(source):
    source.catalog["files"]["interpolation/rife46.onnx"]["sha256"] = "0" * 64
    assert exported.fetch("rife", opener=source.opener)["error"] == "checksum_mismatch"
    assert not list((source.root / "vfi").iterdir())


def test_download_without_pytorch_needs_a_published_repository(source, monkeypatch):
    monkeypatch.setattr(models, "find_spec", lambda name: None)
    source.catalog["repository"] = ""
    assert models.prepare_model("rife", fetch=True)["error"] == "not_published"


def test_every_local_model_is_in_the_manifest():
    exported.manifest.cache_clear()
    assert all(exported._files(profile) for profile in exported._PUBLISHED)


def test_private_source_requires_a_pinned_revision(monkeypatch):
    monkeypatch.delenv("CLIPFLOW_ONNX_SOURCE", raising=False)
    default = exported.manifest.__wrapped__()
    for value in ("owner/models@main", "https://other.example/models@" + "a" * 40):
        monkeypatch.setenv("CLIPFLOW_ONNX_SOURCE", value)
        assert exported.manifest.__wrapped__() == default
    revision = "1" * 40
    monkeypatch.setenv("CLIPFLOW_ONNX_SOURCE", f"owner/models@{revision}")
    assert exported.manifest.__wrapped__() == dict(default, repository="owner/models", revision=revision, private=True)


def test_private_token_stays_on_hub_request(source, monkeypatch):
    from urllib.request import HTTPRedirectHandler

    def open_hub(request, timeout):
        assert request.get_header("Authorization") == "Bearer test-token"
        redirect = HTTPRedirectHandler().redirect_request(
            request, None, 302, "Found", {}, "https://storage.example/object"
        )
        assert redirect.get_header("Authorization") is None
        return source.opener(request, timeout)

    source.catalog["private"] = True
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "test-token")
    monkeypatch.setattr("urllib.request.urlopen", open_hub)
    assert exported.fetch("rife")["status"] == "present"


def test_a_missing_model_asks_for_a_download_and_not_for_pytorch(source, monkeypatch):
    monkeypatch.setattr(settings, "_installed", lambda module: module == "onnxruntime")
    assert settings._modules("rife", ("torch",)) == ("onnxruntime",)
    assert settings._file_missing("rife", ("torch",))
    exported.fetch("rife", opener=source.opener)
    assert not settings._file_missing("rife", ("torch",))


@pytest.mark.parametrize("providers, recurrent, cuda, expected", [
    (["CPUExecutionProvider"], False, True, True),
    (["CPUExecutionProvider"], False, False, False),
    (["DmlExecutionProvider", "CPUExecutionProvider"], False, True, False),
    (["DmlExecutionProvider", "CPUExecutionProvider"], True, True, True),
    (["CUDAExecutionProvider", "CPUExecutionProvider"], True, True, False),
])
def test_pytorch_runs_only_where_it_is_faster(monkeypatch, tmp_path, providers, recurrent, cuda, expected):
    weights = tmp_path / "weights.pt"
    monkeypatch.delenv("CLIPFLOW_ONNX_DEVICE", raising=False)
    monkeypatch.setitem(onnx_runtime.sys.modules, "onnxruntime",
                        SimpleNamespace(get_available_providers=lambda: providers))
    monkeypatch.setitem(onnx_runtime.sys.modules, "torch",
                        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda)))
    monkeypatch.setattr(onnx_runtime, "find_spec", lambda name: name)
    monkeypatch.setattr(onnx_runtime, "select_providers", lambda available: available)
    assert not onnx_runtime.prefer_pytorch(weights, recurrent=recurrent)
    weights.touch()
    assert onnx_runtime.prefer_pytorch(weights, recurrent=recurrent) is expected
