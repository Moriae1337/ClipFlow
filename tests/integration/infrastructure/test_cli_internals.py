"""Frontend parsing and command families retain their observable contracts."""


import pytest


@pytest.fixture(autouse=True)
def pytorch_downloads(monkeypatch):
    """Exercise the original weight formats independently of installed runtimes."""
    from clipflow.setup import models

    monkeypatch.setattr(models, "find_spec", lambda name: object() if name == "torch" else None)
    monkeypatch.setattr(models.exported, "published", lambda: False)
    monkeypatch.setattr(models.exported, "report", lambda profile, workspace: None)


def test_clap_fetch_publishes_only_verified_files(tmp_path, monkeypatch):
    import hashlib

    from clipflow.setup import clap as clap_setup
    from clipflow.setup.models import prepare_model

    target = tmp_path / "clap"
    monkeypatch.setenv("CLIPFLOW_CLAP_DIR", str(target))
    name = "pytorch_model.bin"
    monkeypatch.setattr(clap_setup, "SHA256", {name: hashlib.sha256(b"ok").hexdigest()})
    payloads = iter([b"bad", b"ok"])

    def download(folder):
        folder.mkdir()
        (folder / name).write_bytes(next(payloads))
        (folder / ".cache").mkdir()

    monkeypatch.setattr(clap_setup, "_download", download)
    assert prepare_model("clap")["status"] == "missing"
    assert prepare_model("clap", fetch=True)["invalid_files"] == [name]
    assert not target.exists()
    assert prepare_model("clap", fetch=True)["cache_hit"] is False
    assert list(target.iterdir()) == [target / name]
    assert prepare_model("clap", fetch=True)["cache_hit"] is True
    (target / name).write_bytes(b"custom")
    assert prepare_model("clap", fetch=True)["existing_target_preserved"]
    assert (target / name).read_bytes() == b"custom"


def test_rife_fetch_requires_the_exact_range_and_digest(tmp_path, monkeypatch):
    import hashlib
    import io
    import zlib

    from clipflow.setup import weights as weights_setup
    from clipflow.setup.models import prepare_model

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    target = tmp_path / "rife46.bin"
    payload = zlib.compress(b"weights")[2:-4]
    monkeypatch.setattr(weights_setup, "RIFE_RANGE", (10, 9 + len(payload), 100))
    monkeypatch.setattr(weights_setup, "RIFE_FILE", (7, "other"))
    replies = iter([200, 206, 206])

    def respond(request, timeout):
        assert request.get_header("Range") == f"bytes=10-{9 + len(payload)}"
        response = io.BytesIO(payload)
        response.status = next(replies)
        response.headers = {"Content-Range": f"bytes 10-{9 + len(payload)}/100"}
        return response

    monkeypatch.setattr(weights_setup, "urlopen", respond)
    assert prepare_model("rife")["status"] == "missing"
    assert prepare_model("rife", fetch=True)["error"] == "range_unavailable"
    assert prepare_model("rife", fetch=True)["error"] == "checksum_mismatch"
    assert not target.exists()
    monkeypatch.setattr(weights_setup, "RIFE_FILE", (7, hashlib.sha256(b"weights").hexdigest()))
    assert prepare_model("rife", fetch=True)["cache_hit"] is False
    assert prepare_model("rife", fetch=True)["cache_hit"] is True
    target.write_bytes(b"custom")
    assert prepare_model("rife", fetch=True)["status"] == "invalid"
    assert target.read_bytes() == b"custom"


def test_film_verifies_both_sides_of_conversion(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    import numpy as np

    from clipflow.setup import weights as weights_setup
    from clipflow.setup.models import prepare_model

    monkeypatch.setenv("CLIPFLOW_VFI_DIR", str(tmp_path))
    kernel = np.array([1, 2], dtype="<f4").reshape(1, 1, 2, 1)
    bias = np.array([3], dtype="<f4")
    expected = io.BytesIO()
    np.savez(expected, **{"0": kernel, "1": bias})
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as bundle:
        member = tarfile.TarInfo("variables/variables.data-00000-of-00001")
        raw = kernel.tobytes() + bias.tobytes() + b"metadata"
        member.size = len(raw)
        bundle.addfile(member, io.BytesIO(raw))
    payload = data.getvalue()
    monkeypatch.setattr(weights_setup, "urlopen", lambda *a, **kw: io.BytesIO(payload))
    size = len(expected.getvalue())
    monkeypatch.setattr(weights_setup, "FILM_LAYERS", [(1, 2, 1)])
    monkeypatch.setattr(weights_setup, "FILM_ARCHIVE", (len(payload), "other"))
    monkeypatch.setattr(weights_setup, "FILM_FILE", (size, "other"))
    assert prepare_model("film", fetch=True)["error"] == "checksum_mismatch"
    monkeypatch.setattr(weights_setup, "FILM_ARCHIVE", (len(payload), hashlib.sha256(payload).hexdigest()))
    assert prepare_model("film", fetch=True)["error"] == "checksum_mismatch"
    assert not (tmp_path / "film.npz").exists()
    monkeypatch.setattr(weights_setup, "FILM_FILE", (size, hashlib.sha256(expected.getvalue()).hexdigest()))
    assert prepare_model("film", fetch=True)["cache_hit"] is False
    assert prepare_model("film")["cache_hit"] is True
