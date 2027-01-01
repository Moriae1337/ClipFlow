import pytest

from clipflow.setup import models, settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """Keep every lookup inside the temporary folder, so no real model can be touched."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    for key in (*settings.KEYS, "CLIPFLOW_ENHANCEMENT_DIR", "CLIPFLOW_DEMUCS_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "_applied", set())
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
    assert models.removal_plan("rife")["size"] == 30
    assert models.remove_model("rife")["kind"] == "delete"
    assert not rife.exists() and older.is_file() and film.is_file()
    assert models.removal_plan("rife") is None and models.removal_plan("film") is not None
    with pytest.raises(ValueError, match="nothing"):
        models.remove_model("rife")


def test_a_folder_the_person_chose_is_forgotten_and_kept(tmp_path, monkeypatch):
    own = _write(tmp_path / "custom/.clipflow-models/segmentation/tiny.pt")
    settings.save("CLIPFLOW_SAM_DIR", str(own.parent))
    assert models.removal_plan("sam")["kind"] == "forget"
    models.remove_model("sam")
    assert own.is_file() and "CLIPFLOW_SAM_DIR" not in settings.load()
    monkeypatch.setenv("CLIPFLOW_SAM_DIR", str(own.parent))  # Set outside the settings file: not ours to change.
    assert models.removal_plan("sam") is None


def test_hub_models_go_from_the_shared_cache_without_their_neighbours(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    cache = tmp_path / "hub"
    other = cache / "models--b--other"
    for folder, revision in ((cache / "models--a--used", "1" * 40), (other, "2" * 40)):
        _write(folder / "refs/main").write_text(revision)
        _write(folder / "snapshots" / revision / "model.bin", 50)
    monkeypatch.setattr(models, "model_snapshot", lambda profile, local: cache / "models--a--used/snapshots" / ("1" * 40))
    found = models.removal_plan("whisper")
    assert found["shared"] and found["size"] == 50 and found["folders"] == [str(cache / "models--a--used")]
    checkpoint = _write(tmp_path / "torch/hub/checkpoints/955717e8-8726e21a.th")
    onnx = _write(tmp_path / "data/models/dialogue/htdemucs.onnx")
    models.remove_model("demucs")
    assert not (cache / "models--a--used").exists() and other.is_dir()
    assert not onnx.exists() and checkpoint.is_file()
