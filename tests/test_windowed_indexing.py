"""Fair bounded window workers publish only complete source-time analyses."""
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipflow.application.sources.library_indexing import index_library, library_status
from clipflow.catalog import SourceCatalog


@pytest.fixture
def footage(tmp_path):
    folder = tmp_path / 'videos'
    folder.mkdir()
    def make(name, frames, cuts=()):
        path = folder / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 12, (128, 72))
        assert writer.isOpened()
        colors = [(0, 0, 240), (240, 0, 0), (0, 240, 0)]
        for index in range(frames):
            color = colors[sum(index >= cut for cut in cuts) % 3]
            frame = np.full((72, 128, 3), color, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return path
    return folder, tmp_path / 'library.sqlite3', make


@pytest.mark.parametrize('cut', [23, 24, 25])
def test_window_context_preserves_real_cuts_without_artificial_boundaries(footage, cut):
    folder, db, make = footage
    source = make('cuts.mp4', 72, (cut, 48))
    report = index_library(folder, db, window_seconds=2, workers=2)
    assert report['queue']['counts']['succeeded'] == 1
    assert report['queue']['window_counts'] == {'pending': 0, 'running': 0, 'succeeded': 3, 'failed': 0}
    with SourceCatalog(db) as catalog:
        job = report['queue']['jobs'][0]
        snapshot = catalog.get_analysis(job['source_id'], job['analysis_version'])
        assert [(s['candidate']['source_start'], s['candidate']['source_end']) for s in snapshot['shots']] == [
            (0, cut / 12), (cut / 12, 4), (4, 6),
        ]
        assert catalog.get_source_analysis(job['source_id'], 'missing-legacy') == snapshot
        assert all(s['candidate']['file_path'] == str(source) for s in snapshot['shots'])
        for shot in snapshot['shots']:
            candidate, profile = shot['candidate'], shot['motion_profile']
            assert profile['complete']
            assert all(candidate['source_start'] <= s['time'] < candidate['source_end'] for s in profile['samples'])


def test_scheduler_starts_other_video_and_bounds_parallel_work(footage, monkeypatch):
    from clipflow.application.sources import windowed_indexing as module
    folder, db, make = footage
    make('a-long.mp4', 72, (24, 48))
    make('z-short.mp4', 12)
    actual = module.analyze_window
    barrier, lock = threading.Barrier(2), threading.Lock()
    active, maximum = 0, 0
    def measured(job):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            if job['start_frame'] == 0:
                barrier.wait(timeout=15)
            return actual(job)
        finally:
            with lock:
                active -= 1
    monkeypatch.setattr(module, 'analyze_window', measured)
    starts = []
    def progress(event):
        if event['status'] == 'running':
            starts.append(Path(event['path']).name)
    report = index_library(folder, db, window_seconds=1, workers=2, progress=progress)
    assert starts[:2] == ['a-long.mp4', 'z-short.mp4']
    assert maximum == 2
    assert report['queue']['counts']['succeeded'] == 2


def test_resume_reuses_saved_windows_and_keeps_partial_analysis_hidden(footage, monkeypatch):
    from clipflow.application.sources import windowed_indexing as module
    folder, db, make = footage
    make('long.mp4', 36)
    def interrupt(event):
        if event['status'] == 'succeeded':
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        index_library(folder, db, window_seconds=1, workers=1, progress=interrupt)
    state = library_status(db, windowed=True)
    assert state['window_counts']['succeeded'] == 1
    with SourceCatalog(db) as catalog:
        assert catalog.get_source_analysis(state['jobs'][0]['source_id'], 'missing') is None
    actual, starts = module.analyze_window, []
    def track(job):
        starts.append(job['start_frame'])
        return actual(job)
    monkeypatch.setattr(module, 'analyze_window', track)
    resumed = index_library(folder, db, window_seconds=1, workers=2)['queue']
    assert resumed['counts']['succeeded'] == 1
    assert starts == [12, 24]
    assert resumed['window_counts']['succeeded'] == 3


def test_retry_only_failed_window_and_reuse_from_existing_source_api(footage, monkeypatch):
    from clipflow.application.sources import indexing
    from clipflow.application.sources import windowed_indexing as module
    folder, db, make = footage
    source = make('long.mp4', 36)
    actual = module.analyze_window
    def fail_middle(job):
        if job['start_frame'] == 12:
            raise RuntimeError('window decoder error')
        return actual(job)
    monkeypatch.setattr(module, 'analyze_window', fail_middle)
    first = index_library(folder, db, window_seconds=1, workers=1)['queue']
    assert first['counts']['failed'] == 1
    assert first['window_counts']['succeeded'] == 2
    assert first['window_counts']['failed'] == 1
    calls = []
    def track(job):
        calls.append(job['start_frame'])
        return actual(job)
    monkeypatch.setattr(module, 'analyze_window', track)
    assert index_library(folder, db, window_seconds=1)['queue']['counts']['failed'] == 1
    assert calls == []
    assert index_library(folder, db, window_seconds=1, retry_failed=True)['queue']['counts']['succeeded'] == 1
    assert calls == [12]
    monkeypatch.setattr(indexing, 'extract_source_analysis', lambda *a, **kw: pytest.fail('Whole video decoded again'))
    assert indexing.index_source(source, db, measure_motion=True)['indexing_origin'] == 'catalog'


def test_source_mutation_cannot_publish_any_complete_analysis(footage):
    folder, db, make = footage
    source = make('long.mp4', 36)
    changed = False
    def change(event):
        nonlocal changed
        if event['status'] == 'running' and not changed:
            with source.open('ab') as output:
                output.write(b'changed')
            changed = True
    report = index_library(folder, db, window_seconds=1, workers=2, progress=change)['queue']
    assert report['counts']['failed'] == 1
    with SourceCatalog(db) as catalog:
        assert catalog.connection.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0


@pytest.mark.parametrize('options', [
    {'workers': 0}, {'workers': 17}, {'workers': True},
    {'window_seconds': 0}, {'window_seconds': float('nan')}, {'window_seconds': True},
])
def test_invalid_worker_limits_fail_before_creating_catalog(tmp_path, options):
    db = tmp_path / 'missing.sqlite3'
    with pytest.raises(ValueError):
        index_library(tmp_path, db, **options)
    assert not db.exists()


def test_cli_window_mode_and_status(footage, capsys):
    import json

    from clipflow.interfaces.cli import main
    folder, db, make = footage
    make('clip.mp4', 24)
    assert main(['index-library', '--folder', str(folder), '--catalog', str(db),
                 '--window-seconds', '1', '--workers', '2']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['queue']['window_counts']['succeeded'] == 2
    assert main(['library-status', '--catalog', str(db), '--windowed']) == 0
    assert json.loads(capsys.readouterr().out)['window_counts']['succeeded'] == 2


def test_round_robin_dispatch_does_not_drain_the_longest_video_first(footage):
    folder, db, make = footage
    make('a-long.mp4', 36)
    make('b-short.mp4', 12)
    make('c-medium.mp4', 24)
    started = []
    def progress(event):
        if event['status'] == 'running':
            started.append((Path(event['path']).name, event['start_frame']))
    assert index_library(folder, db, window_seconds=1, workers=1, progress=progress)['queue']['counts']['succeeded'] == 3
    assert started == [('a-long.mp4', 0), ('b-short.mp4', 0), ('c-medium.mp4', 0),
                       ('a-long.mp4', 12), ('c-medium.mp4', 12), ('a-long.mp4', 24)]


def test_existing_window_plan_survives_changed_worker_and_window_settings(footage):
    folder, db, make = footage
    make('long.mp4', 36)
    def interrupt(event):
        if event['status'] == 'succeeded':
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        index_library(folder, db, window_seconds=1, workers=1, progress=interrupt)
    resumed = index_library(folder, db, window_seconds=2, workers=2, decoder_threads=1)
    assert resumed['execution']['decoder_threads'] == 1
    report = resumed['queue']
    assert report['counts']['succeeded'] == 1
    assert [(w['start_frame'], w['end_frame']) for w in report['windows']] == [(0, 12), (12, 24), (24, 36)]


def test_incomplete_worker_payload_cannot_be_persisted_as_success(footage, monkeypatch):
    from clipflow.application.sources import windowed_indexing as module
    folder, db, make = footage
    make('clip.mp4', 24)
    actual = module.analyze_window
    def incomplete(job):
        result = actual(job)
        result['samples'].pop()
        return result
    monkeypatch.setattr(module, 'analyze_window', incomplete)
    report = index_library(folder, db, window_seconds=1)['queue']
    assert report['counts']['failed'] == 1
    assert report['window_counts']['failed'] == 2
    with SourceCatalog(db) as catalog:
        assert catalog.connection.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0


def test_legacy_detector_integer_clock_is_supported(footage, monkeypatch):
    from scenedetect import FrameTimecode

    from clipflow.scenes.adapters import windows as module
    folder, db, make = footage
    make('cuts.mp4', 48, (24,))
    actual = module.AdaptiveDetector
    class LegacyDetector:
        def __init__(self, **kwargs):
            self.detector = actual(**kwargs)
        def process_frame(self, frame_num, frame_img):
            assert type(frame_num) is int
            return [cut.frame_num for cut in self.detector.process_frame(FrameTimecode(frame_num, 12.0), frame_img)]
    monkeypatch.setattr(module, 'AdaptiveDetector', LegacyDetector)
    monkeypatch.setattr(module.scenedetect, '__version__', '0.6.7')
    report = index_library(folder, db, window_seconds=1)['queue']
    assert report['counts']['succeeded'] == 1
    assert report['jobs'][0]['shot_count'] == 2


@pytest.mark.parametrize('rate', ['24', '30', '30000/1001'])
def test_fractional_rates_and_nonzero_stream_origin(footage, rate):
    import subprocess
    folder, db, _ = footage
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', f'color=c=red:s=160x90:r={rate}:d=2',
        '-c:v', 'libx264', '-an', '-output_ts_offset', '2', str(folder / 'offset.mp4'),
    ], check=True, capture_output=True)
    report = index_library(folder, db, window_seconds=.5, workers=2)['queue']
    assert report['counts']['succeeded'] == 1
    assert report['jobs'][0]['shot_count'] == 1


def test_variable_frame_clock_fails_without_publishing_a_wrong_timeline(footage):
    import subprocess
    folder, db, _ = footage
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'color=c=red:s=160x90:r=12:d=2',
        '-vf', r'setpts=if(lt(N\,12)\,N/(12*TB)\,(12+2*(N-12))/(12*TB))',
        '-fps_mode', 'vfr', '-c:v', 'libx264', str(folder / 'variable.mp4'),
    ], check=True, capture_output=True)
    report = index_library(folder, db, window_seconds=.5)['queue']
    assert report['counts']['failed'] == 1
    with SourceCatalog(db) as catalog:
        assert catalog.connection.execute('SELECT count(*) FROM analyses').fetchone()[0] == 0


def test_nonfinite_decoder_timestamps_are_rejected(footage, monkeypatch):
    from clipflow.scenes.adapters import windows as module
    folder, db, make = footage
    make('clip.mp4', 12)
    actual = module.cv2.VideoCapture
    class Capture:
        def __init__(self, *args):
            self.inner = actual(*args)
        def __getattr__(self, name):
            return getattr(self.inner, name)
        def get(self, prop):
            return float('nan') if prop == cv2.CAP_PROP_POS_MSEC else self.inner.get(prop)
    monkeypatch.setattr(module.cv2, 'VideoCapture', Capture)
    assert index_library(folder, db, window_seconds=1)['queue']['counts']['failed'] == 1


def test_window_decoder_is_bounded_without_changing_global_opencv_threads(footage):
    from clipflow.scenes.adapters import windows as module
    _, _, make = footage
    source = make('bounded.mp4', 12)
    global_threads = cv2.getNumThreads()
    cap = module._open_window_capture(str(source), decoder_threads=1)
    try:
        assert cap.isOpened()
        assert cap.getBackendName() == 'FFMPEG'
        assert cap.get(cv2.CAP_PROP_N_THREADS) == 1
        assert cap.read()[0]
    finally:
        cap.release()
    assert cv2.getNumThreads() == global_threads


@pytest.mark.parametrize('opened,actual_threads', [(False, 0), (True, 16)])
def test_window_decoder_rejects_unenforced_budget_and_releases(monkeypatch, opened, actual_threads):
    from clipflow.scenes.adapters import windows as module
    released = []
    class Capture:
        def isOpened(self): return opened
        def get(self, prop): return actual_threads
        def release(self): released.append(True)
    monkeypatch.setattr(module.cv2, 'VideoCapture', lambda *args: Capture())
    with pytest.raises(ValueError, match='decoder'):
        module._open_window_capture('unsupported.mp4', decoder_threads=1)
    assert released == [True]


@pytest.mark.parametrize('decoder_threads', [-1, 17, True])
def test_invalid_decoder_budget_fails_before_creating_catalog(tmp_path, decoder_threads):
    database = tmp_path / 'missing.sqlite3'
    with pytest.raises(ValueError, match='Decoder threads'):
        index_library(tmp_path, database, decoder_threads=decoder_threads)
    assert not database.exists()


def test_cli_passes_explicit_decoder_budget_to_planning_and_all_windows(footage, monkeypatch, capsys):
    import json

    from clipflow.interfaces.cli import main
    from clipflow.scenes.adapters import windows as module
    folder, db, make = footage
    make('first.mp4', 24)
    make('second.mp4', 12)
    original = module._open_window_capture
    budgets = []
    def capture(path, decoder_threads=0):
        budgets.append(decoder_threads)
        return original(path, decoder_threads=decoder_threads)
    monkeypatch.setattr(module, '_open_window_capture', capture)
    assert main(['index-library', '--folder', str(folder), '--catalog', str(db),
                 '--window-seconds', '1', '--workers', '2', '--decoder-threads', '2']) == 0
    assert json.loads(capsys.readouterr().out)['queue']['counts']['succeeded'] == 2
    assert len(budgets) == 5 and set(budgets) == {2}
    implicit = index_library(folder, db.with_name('budget-only.sqlite3'), decoder_threads=1)
    assert implicit['execution'] == {'workers': 1, 'decoder_threads': 1, 'decoder_policy': 'explicit_ffmpeg_budget'}
    assert implicit['queue']['counts']['succeeded'] == 2
    assert implicit['queue']['window_counts']['succeeded'] == 2


def test_default_decoder_retains_existing_backend_selection(monkeypatch):
    from clipflow.scenes.adapters import windows as module
    calls = []
    sentinel = object()
    monkeypatch.setattr(module.cv2, 'VideoCapture', lambda *args: (calls.append(args) or sentinel))
    assert module._open_window_capture('source.mp4') is sentinel
    assert calls == [('source.mp4',)]
