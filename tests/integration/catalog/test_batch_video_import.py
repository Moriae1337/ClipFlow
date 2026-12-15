"""Folder inventory uses durable metadata without scene analysis or model calls."""
import json
import shutil
import subprocess

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.interfaces.cli import main


@pytest.fixture
def video_folder(tmp_path):
    folder = tmp_path / 'videos'
    folder.mkdir()
    video = folder / 'camera.MP4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
        'color=c=red:s=160x90:r=24:d=1', '-c:v', 'libx264', '-an', str(video),
    ], check=True, capture_output=True)
    return folder


def test_audio_stream_inventory(video_folder, tmp_path):
    from clipflow.application.sources.inventory import probe_audio_streams

    source = video_folder / "camera.MP4"
    assert probe_audio_streams(source) == []

    target = tmp_path / "tracks.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", str(source),
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=1",
        "-map", "0:v", "-map", "1:a", "-map", "1:a",
        "-metadata:s:a:0", "language=eng",
        "-metadata:s:a:1", "language=ukr",
        "-disposition:a:0", "original",
        "-disposition:a:1", "default+dub",
        "-c:v", "copy", "-c:a", "pcm_s16le", str(target),
    ], check=True, capture_output=True)

    first, second = probe_audio_streams(target)
    assert (first["audio_index"], first["stream_index"]) == (0, 1)
    assert (second["audio_index"], second["stream_index"]) == (1, 2)
    assert first["language"] == "eng"
    assert second["language"] == "ukr"
    assert first["roles"] == ["original"]
    assert second["roles"] == ["dub"]
    assert not first["default"] and second["default"]
    assert second["sample_rate"] == 44100
    assert second["channels"] == 1


def import_folder(folder, catalog):
    from clipflow.application.sources.inventory import import_videos
    return import_videos(folder, catalog)


def test_import_nested_videos_persists_metadata_and_is_idempotent(video_folder, tmp_path, monkeypatch):
    folder = video_folder
    (folder / 'nested').mkdir()
    shutil.copyfile(folder / 'camera.MP4', folder / 'nested' / 'copy.mov')
    (folder / 'notes.txt').write_text('not a video')
    catalog_path = tmp_path / 'catalog.sqlite3'
    report = import_folder(folder, catalog_path)
    assert report['counts'] == {'added': 2, 'skipped': 0, 'errors': 0}
    assert len(report['files']) == 2
    with SourceCatalog(catalog_path) as catalog:
        row = catalog.get_media_file(folder / 'camera.MP4')
        assert row['duration_seconds'] == pytest.approx(1)
        assert row['fps'] == '24/1'
        assert (row['width'], row['height'], row['has_audio']) == (160, 90, False)
        assert len(row['source_id']) == 64
        assert catalog.connection.execute('SELECT count(*) FROM sources').fetchone()[0] == 1
        assert catalog.connection.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0
    # Reopening must reuse metadata, not probe/hash every long video again.
    from clipflow.application.sources import inventory
    monkeypatch.setattr(inventory, '_probe_video', lambda _: pytest.fail('Unchanged file probed'))
    assert import_folder(folder, catalog_path)['counts'] == {'added': 0, 'skipped': 2, 'errors': 0}


def test_corrupt_file_does_not_block_other_files_and_can_be_retried(video_folder, tmp_path):
    broken = video_folder / 'a-broken.mp4'
    broken.write_bytes(b'not a video')
    catalog = tmp_path / 'catalog.sqlite3'
    report = import_folder(video_folder, catalog)
    assert report['counts'] == {'added': 1, 'skipped': 0, 'errors': 1}
    failure = next(f for f in report['files'] if f['status'] == 'error')
    assert failure['path'] == str(broken.resolve())
    assert failure['error']
    with SourceCatalog(catalog) as store:
        assert store.get_media_file(broken) is None
    shutil.copyfile(video_folder / 'camera.MP4', broken)
    assert import_folder(video_folder, catalog)['counts'] == {'added': 1, 'skipped': 1, 'errors': 0}


def test_changed_file_is_reimported_with_audio_metadata(video_folder, tmp_path):
    catalog = tmp_path / 'catalog.sqlite3'
    import_folder(video_folder, catalog)
    video = video_folder / 'camera.MP4'
    with SourceCatalog(catalog) as store:
        old_id = store.get_media_file(video)['source_id']
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'lavfi', '-i',
        'color=c=blue:s=192x108:r=30:d=2', '-f', 'lavfi', '-i',
        'sine=duration=2', '-c:v', 'libx264', '-c:a', 'aac', str(video),
    ], check=True, capture_output=True)
    assert import_folder(video_folder, catalog)['counts']['added'] == 1
    with SourceCatalog(catalog) as store:
        row = store.get_media_file(video)
        assert row['source_id'] != old_id
        assert row['has_audio'] is True
        assert row['fps'] == '30/1'
        assert row['duration_seconds'] == pytest.approx(2)
        assert (row['width'], row['height']) == (192, 108)


def test_cli_reports_partial_failure_and_empty_folder(video_folder, tmp_path, capsys, monkeypatch):
    from clipflow.application.mcp.workspace import Workspace

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "shared"))
    catalog = Workspace(tmp_path).catalog()
    (video_folder / 'broken.mkv').write_bytes(b'bad')
    assert main(['import-videos', '--folder', str(video_folder)]) == 1
    assert catalog.is_file()
    report = json.loads(capsys.readouterr().out)
    assert report['counts'] == {'added': 1, 'skipped': 0, 'errors': 1}
    empty = tmp_path / 'empty'
    empty.mkdir()
    explicit = ".clipflow-library/catalog.sqlite3"
    assert main(['import-videos', '--folder', str(empty), '--catalog', explicit]) == 0
    assert (tmp_path / explicit).is_file()
    assert json.loads(capsys.readouterr().out)['counts'] == {'added': 0, 'skipped': 0, 'errors': 0}


def test_missing_folder_and_unsafe_catalog_fail_before_writing(video_folder, tmp_path):
    missing_catalog = tmp_path / 'not-created.sqlite3'
    with pytest.raises(ValueError, match='directory'):
        import_folder(tmp_path / 'missing', missing_catalog)
    assert not missing_catalog.exists()
    video = video_folder / 'camera.MP4'
    before = video.read_bytes()
    with pytest.raises(ValueError, match='Catalog'):
        import_folder(video_folder, video)
    assert video.read_bytes() == before


def test_mutation_during_probe_does_not_publish_inventory(video_folder, tmp_path, monkeypatch):
    from clipflow.application.sources import inventory
    original = inventory._probe_video
    def change_file(path):
        metadata = original(path)
        with path.open('ab') as output:
            output.write(b'changed')
        return metadata
    monkeypatch.setattr(inventory, '_probe_video', change_file)
    catalog = tmp_path / 'catalog.sqlite3'
    report = import_folder(video_folder, catalog)
    assert report['counts'] == {'added': 0, 'skipped': 0, 'errors': 1}
    assert 'changed' in report['files'][0]['error'].lower()
    with SourceCatalog(catalog) as store:
        assert store.get_media_file(video_folder / 'camera.MP4') is None


def test_symlink_files_and_directories_are_not_imported(video_folder, tmp_path):
    (video_folder / 'alias.mp4').symlink_to(video_folder / 'camera.MP4')
    outside = tmp_path / 'outside'
    outside.mkdir()
    shutil.copyfile(video_folder / 'camera.MP4', outside / 'outside.mp4')
    (video_folder / 'linked').symlink_to(outside, target_is_directory=True)
    report = import_folder(video_folder, tmp_path / 'catalog.sqlite3')
    assert report['counts'] == {'added': 1, 'skipped': 0, 'errors': 0}


def test_interrupted_import_keeps_committed_files(video_folder, tmp_path, monkeypatch):
    from clipflow.application.sources import inventory
    shutil.copyfile(video_folder / 'camera.MP4', video_folder / 'second.mp4')
    original = inventory._probe_video
    def interrupt_second(path):
        if path.name == 'second.mp4':
            raise KeyboardInterrupt
        return original(path)
    monkeypatch.setattr(inventory, '_probe_video', interrupt_second)
    catalog = tmp_path / 'catalog.sqlite3'
    with pytest.raises(KeyboardInterrupt):
        import_folder(video_folder, catalog)
    with SourceCatalog(catalog) as store:
        assert store.get_media_file(video_folder / 'camera.MP4') is not None
        assert store.get_media_file(video_folder / 'second.mp4') is None
    monkeypatch.setattr(inventory, '_probe_video', original)
    assert import_folder(video_folder, catalog)['counts'] == {'added': 1, 'skipped': 1, 'errors': 0}


def test_audio_only_file_is_reported_as_error(video_folder, tmp_path):
    audio = video_folder / 'audio.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'sine=duration=1',
        '-c:a', 'aac', str(audio),
    ], check=True, capture_output=True)
    report = import_folder(video_folder, tmp_path / 'catalog.sqlite3')
    assert report['counts'] == {'added': 1, 'skipped': 0, 'errors': 1}
    assert 'invalid video' in next(f['error'] for f in report['files'] if f['status'] == 'error')
