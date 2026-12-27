"""Removing models deletes only the model's own files, from places ClipFlow manages."""

import os

import pytest

from clipflow.setup import downloads, models, removal, settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Keep every lookup inside the temporary folder, so no real model can be touched."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    for key in (*settings.KEYS, "CLIPFLOW_ENHANCEMENT_DIR", "CLIPFLOW_DEMUCS_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "_applied", set())
    monkeypatch.setattr(settings, "CHECKOUT_MODELS", tmp_path / "checkout/.clipflow-models")
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))

    def missing(profile, local_only):
        raise FileNotFoundError
    monkeypatch.setattr(models, "model_snapshot", missing)


def _write(path, size=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"w" * size)
    return path


def test_remove_leaves_other_stores_and_neighbouring_models_intact(tmp_path):
    rife = _write(tmp_path / "data/models/interpolation/rife46.bin", 30)
    film = _write(tmp_path / "data/models/interpolation/film.npz")
    older = _write(tmp_path / "checkout/.clipflow-models/interpolation/rife46.bin", 30)
    assert removal.plan("rife")["size"] == 30
    assert removal.remove("rife")["kind"] == "delete"
    assert not rife.exists() and older.is_file() and film.is_file()
    assert removal.plan("rife") is None and removal.plan("film") is not None
    with pytest.raises(ValueError, match="nothing"):
        removal.remove("rife")


def test_a_folder_the_person_chose_is_forgotten_and_kept(tmp_path, monkeypatch):
    own = _write(tmp_path / "custom/.clipflow-models/segmentation/tiny.pt")
    settings.save("CLIPFLOW_SAM_DIR", str(own.parent))
    assert removal.plan("sam")["kind"] == "forget"
    removal.remove("sam")
    assert own.is_file() and "CLIPFLOW_SAM_DIR" not in settings.load()
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(own.parent))  # Set outside the settings file: not ours to change.
    assert removal.plan("sam") is None


def test_a_clap_folder_with_other_files_is_left_alone(tmp_path):
    model = _write(tmp_path / "data/models/clap/pytorch_model.bin")
    note = _write(model.with_name("notes.txt"))
    assert removal.plan("clap") is None
    note.unlink()
    removal.remove("clap")
    assert not model.parent.exists()  # An empty folder would block the next download.


def test_hub_models_go_from_the_shared_cache_without_their_neighbours(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    cache = tmp_path / "hub"
    for name in ("models--a--used", "models--b--other"):
        _write(cache / name / "refs/main").write_text("1" * 40)
        _write(cache / name / "snapshots" / ("1" * 40) / "model.bin", 50)
    other = cache / "models--b--other"
    other.joinpath("snapshots", "1" * 40).rename(other / "snapshots" / ("2" * 40))
    other.joinpath("refs/main").write_text("2" * 40)
    monkeypatch.setattr(models, "model_snapshot", lambda profile, local: cache / "models--a--used/snapshots" / ("1" * 40))
    found = removal.plan("whisper")
    assert found["shared"] and found["size"] == 50 and found["folders"] == [str(cache / "models--a--used")]
    checkpoint = _write(tmp_path / "torch/hub/checkpoints/955717e8-8726e21a.th")
    onnx = _write(tmp_path / "data/models/dialogue/htdemucs.onnx")
    removal.remove("demucs")
    assert not (cache / "models--a--used").exists() and other.is_dir()
    assert not onnx.exists() and checkpoint.is_file()


def test_a_model_in_use_or_downloading_stays(tmp_path, monkeypatch):
    model = _write(tmp_path / "data/models/enhancement/anime.pth")
    downloads._write(downloads._file("upscale_anime"), dict(state="running", updated=9e12))
    with pytest.raises(ValueError, match="downloading"):
        removal.remove("upscale_anime")
    downloads.clear("upscale_anime")

    def busy(source, target):
        raise PermissionError
    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", busy)
        with pytest.raises(ValueError, match="using this model"):
            removal.remove("upscale_anime")
    assert model.is_file()
    with pytest.raises(ValueError, match="Unknown"):
        removal.remove("../elsewhere")
