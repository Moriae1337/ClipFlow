"""Exercise the isolated storage prototype without touching a configured project."""

import json
import subprocess
from pathlib import Path

import pytest
from benchmarks.segment_store import TrialStore

from clipflow.live.edits.versions import session_files
from clipflow.live.review import descriptions, feedback


def video(root: Path, color: str) -> Path:
    path = root / f"{color}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:size=96x64:rate=30000/1001:d=1",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=1", "-c:v", "libx264", "-g", "12",
                    "-bf", "3", "-c:a", "aac", "-movflags", "+faststart", str(path)], check=True)
    return path


def test_restore_bytes_tracks_notes_and_identity(tmp_path: Path) -> None:
    store = TrialStore(tmp_path / "trial", capacity=1)
    first, other = video(tmp_path, "red"), video(tmp_path, "blue")
    a = store.add(first, "Review the first frame.")
    key, = session_files(store.live)
    feedback.add(store.live, key, "A note", 0, 0, 0, 0)
    b = store.add(other, "Compare the color here.")
    assert not a.exists() and b.exists()
    assert store.open(a).read_bytes() == first.read_bytes()
    assert not b.exists() and session_files(store.live) == {key: a}
    assert descriptions.read(a) == "Review the first frame."
    assert feedback.notes(store.live)[0]["text"] == "A note"
    assert store.open(b).read_bytes() == other.read_bytes()
    assert len(store.files) == 2


def test_bad_block_never_replaces_playable_version(tmp_path: Path) -> None:
    store = TrialStore(tmp_path / "trial", capacity=1)
    a = store.add(video(tmp_path, "red"), "First cut for review.")
    b = store.add(video(tmp_path, "green"), "Green version for review.")
    group = json.loads(store.recipes[a].read_text())["groups"][0]
    (store.blocks / next(iter(group["keys"].values()))).write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum|Invalid packet range"):
        store.open(a)
    assert not a.exists() and store.open(b).is_file()
    with pytest.raises(FileExistsError):
        TrialStore(tmp_path / "trial")


def test_recent_versions_need_no_blocks_until_archival(tmp_path: Path) -> None:
    store = TrialStore(tmp_path / "trial")
    a = store.add(video(tmp_path, "red"), "First cut for review.")
    b = store.add(video(tmp_path, "green"), "Green version for review.")
    assert not list(store.blocks.iterdir())
    c = store.add(video(tmp_path, "blue"), "Compare all three cuts.", defer=True)
    assert a.exists() and b.exists() and c.exists()
    store.trim()
    assert not a.exists() and b.exists() and c.exists()
    assert list(store.recipes) == [a]


def test_standalone_recovery_and_audio_only_edits(tmp_path: Path) -> None:
    from clipflow.live.edits.segments import restore_copy

    store = TrialStore(tmp_path / "history", capacity=1)
    first = video(tmp_path, "red")
    alternate = tmp_path / "alternate.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(first), "-f", "lavfi", "-i",
                    "sine=frequency=700:duration=1", "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart", str(alternate)], check=True)
    a = store.add(first, "Test an original version.")
    b = store.add(alternate, "Change only the sound.")
    store.add(video(tmp_path, "blue"), "Replace the background color.")
    recipes = [store.recipes[a], store.recipes[b]]
    del store

    def track_keys(path: Path, stream: str) -> list[str]:
        groups = json.loads(path.read_text())["groups"]
        return [g["keys"][stream] for g in groups if stream in g["keys"]]

    assert track_keys(recipes[0], "0") == track_keys(recipes[1], "0") != []
    assert track_keys(recipes[0], "1") != track_keys(recipes[1], "1")
    saved = tmp_path / "restored.mp4"
    restore_copy(recipes[0], saved)
    assert saved.read_bytes() == first.read_bytes()
    with pytest.raises(FileExistsError):
        restore_copy(recipes[1], saved)
    assert saved.read_bytes() == first.read_bytes()
