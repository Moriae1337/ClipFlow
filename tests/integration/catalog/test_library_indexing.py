"""Folder indexing through durable windows: inventory, locking and offline CLI integration."""
import json
import shutil
import subprocess

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.interfaces.cli import main


@pytest.fixture
def library_media(tmp_path):
    folder = tmp_path / 'videos'
    folder.mkdir()
    for color in ('red', 'blue'):
        subprocess.run([
            'ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
            f'color=c={color}:s=160x90:r=24:d=2', '-c:v', 'libx264', '-an', str(folder / f'{color}.mp4'),
        ], check=True, capture_output=True)
    return folder, tmp_path / 'library.sqlite3'


def test_real_cli_indexes_folder_and_reuses_success(library_media, monkeypatch, capsys):
    folder, db = library_media
    shutil.copyfile(folder / 'red.mp4', folder / 'copy.mp4')
    (folder / 'broken.mkv').write_bytes(b'bad')
    args = ['index-library', '--folder', str(folder), '--catalog', str(db)]
    assert main(args) == 1  # good videos succeed despite corrupt inventory entry
    report = json.loads(capsys.readouterr().out)
    assert report['inventory']['counts'] == {'added': 3, 'skipped': 0, 'errors': 1}
    assert report['queue']['counts'] == {'pending': 0, 'running': 0, 'succeeded': 2, 'failed': 0}
    assert all(job['attempts'] == 1 and job['shot_count'] > 0 for job in report['queue']['jobs'])
    with SourceCatalog(db) as catalog:
        assert catalog.connection.execute('SELECT count(*) FROM analyses').fetchone()[0] == 2
    from clipflow.application.sources import windowed_indexing
    monkeypatch.setattr(windowed_indexing, 'analyze_window', lambda *a, **kw: pytest.fail('Ready source reindexed'))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)['queue']['counts']['succeeded'] == 2
    assert main(['library-status', '--catalog', str(db)]) == 0
    assert json.loads(capsys.readouterr().out)['counts']['succeeded'] == 2


def test_worker_lock_rejects_overlap_without_resetting_active_job(library_media):
    from clipflow.application.sources.library_indexing import index_library, library_status
    folder, db = library_media
    checked = []
    def check_overlap(event):
        if event['status'] == 'running':
            # A fresh process proves this is an OS lock, not just Python state.
            code = '''
import sys
from pathlib import Path
from clipflow.application.sources.library_indexing import index_library
try:
    index_library(Path(sys.argv[1]), Path(sys.argv[2]))
except RuntimeError as error:
    assert 'indexing' in str(error)
    sys.exit(0)
sys.exit(9)
'''
            import sys
            result = subprocess.run([sys.executable, '-c', code, str(folder), str(db)],
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stderr
            assert library_status(db)['counts']['running'] == 1
            checked.append(True)
    assert index_library(folder, db, workers=1, progress=check_overlap)['queue']['counts']['succeeded'] == 2
    assert checked == [True, True]


def test_status_does_not_create_missing_database(tmp_path):
    from clipflow.application.sources.library_indexing import library_status
    db = tmp_path / 'missing.sqlite3'
    with pytest.raises(ValueError, match='exist'):
        library_status(db)
    assert not db.exists()


def test_reimport_after_content_change_excludes_obsolete_jobs_from_progress(library_media):
    from clipflow.application.sources.library_indexing import index_library, library_status
    folder, db = library_media
    def change_on_claim(event):
        if event['status'] == 'running':
            with open(event['path'], 'ab') as output:
                output.write(b'new bytes')
    assert index_library(folder, db, progress=change_on_claim)['queue']['counts']['failed'] == 2
    current = index_library(folder, db)['queue']
    assert current['counts'] == {'pending': 0, 'running': 0, 'succeeded': 2, 'failed': 0}
    assert library_status(db)['counts'] == current['counts']
    with SourceCatalog(db) as catalog:
        # Keep the obsolete failure history for diagnostics, but don't poison current progress.
        assert catalog.connection.execute('SELECT count(*) FROM indexing_jobs').fetchone()[0] == 4


def test_v8_migration_failure_preserves_inventory(tmp_path, monkeypatch):
    import sqlite3
    from dataclasses import replace

    from clipflow.infrastructure import migrations
    db = tmp_path / 'v7.sqlite3'
    with sqlite3.connect(db) as connection:
        for version in range(1, 8):
            for statement in migrations.MIGRATIONS[version].statements:
                connection.execute(statement)
        connection.execute("INSERT INTO sources VALUES ('source','saved.mp4')")
        connection.execute("INSERT INTO media_files VALUES ('saved.mp4','source','{}','{}')")
        connection.execute('PRAGMA user_version=7')
    monkeypatch.setitem(migrations.MIGRATIONS, 8, replace(
        migrations.MIGRATIONS[8], statements=(*migrations.MIGRATIONS[8].statements, 'INVALID SQL'),
    ))
    with pytest.raises(sqlite3.OperationalError):
        SourceCatalog(db)
    with sqlite3.connect(db) as connection:
        assert connection.execute('PRAGMA user_version').fetchone()[0] == 7
        assert connection.execute('SELECT * FROM media_files').fetchall() == [('saved.mp4', 'source', '{}', '{}')]
        assert not connection.execute("SELECT name FROM sqlite_master WHERE name='indexing_jobs'").fetchall()


def test_remaining_copy_in_another_folder_can_resume_after_representative_changes(library_media):
    from clipflow.application.sources.library_indexing import index_library, library_status
    folder, db = library_media
    (folder / 'red.mp4').unlink()
    first = index_library(folder, db)['queue']['jobs'][0]
    other = folder.parent / 'other'
    other.mkdir()
    copy = other / 'copy.mp4'
    shutil.copyfile(folder / 'blue.mp4', copy)
    index_library(other, db)
    # Simulate a worker killed after claiming the duplicate, then that location being replaced.
    with SourceCatalog(db) as catalog:
        catalog.connection.execute("UPDATE indexing_jobs SET status='running' WHERE job_id=?", (first['job_id'],))
        catalog.connection.commit()
    with copy.open('ab') as output:
        output.write(b'changed duplicate')
    report = index_library(other, db)['queue']
    assert report['counts'] == {'pending': 0, 'running': 0, 'succeeded': 2, 'failed': 0}
    original = next(job for job in report['jobs'] if job['source_id'] == first['source_id'])
    assert original['path'] == str((folder / 'blue.mp4').resolve())
    assert original['attempts'] == 3
    assert library_status(db)['counts']['succeeded'] == 2
