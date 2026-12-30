"""Source fingerprints reuse a digest only while the file signature is unchanged."""

import hashlib
import os

from clipflow.core.files import fingerprint_source


def test_unchanged_source_is_hashed_once_and_a_changed_one_again(tmp_path, monkeypatch):
    source = tmp_path / "episode.mp4"
    source.write_bytes(b"first")
    opened = []
    real_open = type(source).open

    def counting_open(self, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if self == source and mode == "rb":
            opened.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(type(source), "open", counting_open)
    first = fingerprint_source(source)
    assert first == hashlib.sha256(b"first").hexdigest()
    assert fingerprint_source(source) == first
    assert len(opened) == 1

    source.write_bytes(b"second, longer")
    assert fingerprint_source(source) == hashlib.sha256(b"second, longer").hexdigest()
    stat = source.stat()
    source.write_bytes(b"third, longer!")  # same size; the restored mtime alone must not hide it
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert fingerprint_source(source) == hashlib.sha256(b"third, longer!").hexdigest()
    assert len(opened) == 3
