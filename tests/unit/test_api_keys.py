import json
import os

import pytest

from clipflow.application import api_keys


class FakeStore:
    """Stands in for the system credential store; tests never touch the real one."""

    def __init__(self):
        self.items = {}

    def get_keyring(self):
        return self

    def get_password(self, service, key):
        return self.items.get((service, key))

    def set_password(self, service, key, value):
        self.items[(service, key)] = value

    def delete_password(self, service, key):
        del self.items[(service, key)]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPFLOW_SETTINGS", str(tmp_path / "settings.json"))
    for key in api_keys.NAMES:
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def test_without_a_credential_store_keys_go_to_a_separate_owner_file(home, monkeypatch):
    monkeypatch.setattr(api_keys, "_keyring", lambda: None)
    with pytest.raises(ValueError):
        api_keys.save("PIXABAY_API_KEY", "two words")
    assert api_keys.save("PIXABAY_API_KEY", " abcd1234 ") == "file"
    assert not (home / "settings.json").exists()  # Never in the settings file.
    assert json.loads((home / "secrets.json").read_text()) == {"PIXABAY_API_KEY": "abcd1234"}
    if os.name != "nt":
        assert (home / "secrets.json").stat().st_mode & 0o777 == 0o600
    row = next(r for r in api_keys.describe() if r["key"] == "PIXABAY_API_KEY")
    assert row["where"] == "file" and row["tail"] == "1234" and "abcd" not in json.dumps(row)
    environ = {"GEMINI_API_KEY": "from-env"}
    assert api_keys.apply(environ) == ["PIXABAY_API_KEY"] and environ["GEMINI_API_KEY"] == "from-env"
    assert api_keys.apply({"PIXABAY_API_KEY": "outside"}) == []  # The environment wins.
    api_keys.remove("PIXABAY_API_KEY")
    assert not (home / "secrets.json").exists() and api_keys.get("PIXABAY_API_KEY") == ("", "")


def test_a_credential_store_takes_keys_and_clears_the_file_copy(home, monkeypatch):
    monkeypatch.setattr(api_keys, "_keyring", lambda: None)
    api_keys.save("FISH_API_KEY", "old-key-0000")
    store = FakeStore()
    monkeypatch.setattr(api_keys, "_keyring", lambda: store)
    assert api_keys.save("FISH_API_KEY", "new-key-9999") == "keyring"
    assert store.items == {("clipflow", "FISH_API_KEY"): "new-key-9999"}
    assert not (home / "secrets.json").exists()
    assert api_keys.get("FISH_API_KEY") == ("new-key-9999", "keyring")
    api_keys.remove("FISH_API_KEY")
    assert store.items == {}
