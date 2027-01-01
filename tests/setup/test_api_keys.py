import json
import os
from types import SimpleNamespace

import pytest

from clipflow.setup import api_keys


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
    api_keys.remove("PIXABAY_API_KEY")
    assert not (home / "secrets.json").exists() and api_keys.get("PIXABAY_API_KEY") == ("", "")


def test_a_credential_store_takes_keys_and_clears_the_file_copy(home, monkeypatch):
    monkeypatch.setattr(api_keys, "_keyring", lambda: None)
    api_keys.save("FREESOUND_API_KEY", "old-key-0000")
    store = FakeStore()
    monkeypatch.setattr(api_keys, "_keyring", lambda: store)
    assert api_keys.save("FREESOUND_API_KEY", "new-key-9999") == "keyring"
    assert store.items == {("clipflow", "FREESOUND_API_KEY"): "new-key-9999"}
    assert not (home / "secrets.json").exists()
    assert api_keys.get("FREESOUND_API_KEY") == ("new-key-9999", "keyring")
    api_keys.remove("FREESOUND_API_KEY")
    assert store.items == {}


@pytest.fixture
def store(home, monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(api_keys, "_keyring", lambda: store)
    monkeypatch.setattr(api_keys, "_applied", {})
    return store


def test_reload_saved_keys_without_disclosing_or_overwriting_environment(store, monkeypatch):
    key = "FISH_API_KEY"
    monkeypatch.setenv(key, "")
    api_keys.save(key, "first-1234")
    report = api_keys.refresh()
    assert report["fish"] == dict(state="configured", source="keyring")
    assert "1234" not in json.dumps(report)
    api_keys.save(key, "second-5678")
    api_keys.refresh()
    assert os.environ[key] == "second-5678"
    api_keys.remove(key)
    assert api_keys.refresh()["fish"]["state"] in ("missing", "not_visible")
    assert key not in os.environ
    api_keys.save(key, "third")
    api_keys.refresh()
    monkeypatch.setenv(key, "override")
    api_keys.remove(key)
    assert api_keys.refresh()["fish"]["source"] == "environment"
    assert os.environ[key] == "override"


def test_service_check_never_follows_redirects_or_returns_key(monkeypatch):
    calls = []
    monkeypatch.setenv("PIXABAY_API_KEY", "test-token")
    response = SimpleNamespace(status=302, read=lambda _: b'{"hits":[]}')
    client = SimpleNamespace(request=lambda method, path, headers: calls.append((method, path)),
                             getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(api_keys, "HTTPSConnection", lambda host, timeout: client)
    result = api_keys.check("PIXABAY_API_KEY")
    assert len(calls) == 1 and "test-token" in calls[0][1]
    assert "test-token" not in result and "successful" not in result
    response.status = 200
    assert api_keys.check("PIXABAY_API_KEY") == "Connection successful."
