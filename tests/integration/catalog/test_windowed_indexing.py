"""Fair bounded window workers publish only complete source-time analyses."""
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipflow.source.catalog.catalog_store import SourceCatalog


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


def test_direct_index_source_publishes_a_window_analysis_the_catalog_reuses(footage, monkeypatch):
    from clipflow.source import preparation as indexing
    from clipflow.source.catalog.catalog_cache import fingerprint_source
    from clipflow.source.scenes.shot_bounds import SOURCE_ANALYSIS_VERSION

    folder, db, make = footage
    source = make('direct.mp4', 36, cuts=(12, 24))
    first = indexing.index_source(source, db, workers=2)
    assert first['indexing_origin'] == 'analysis' and len(first['shots']) == 3
    with SourceCatalog(db) as catalog:
        found = catalog.get_source_analysis(fingerprint_source(source), SOURCE_ANALYSIS_VERSION)
    assert found['analysis_version'].startswith('source-window-v1-')
    assert found['analysis_id'] == first['analysis_id']
    monkeypatch.setattr(indexing, 'analyze_source_any_rate', lambda *a, **kw: pytest.fail('Source re-cut'))
    again = indexing.index_source(source, db)
    assert again['indexing_origin'] == 'catalog' and again['analysis_id'] == first['analysis_id']


def _variable_rate_video(folder):
    """Red until 2.0 s then blue; frames after 1 s are spaced twice as far apart."""
    import subprocess
    constant = folder / 'constant-source.mp4'
    writer = cv2.VideoWriter(str(constant), cv2.VideoWriter_fourcc(*'mp4v'), 12, (160, 90))
    for index in range(24):
        writer.write(np.full((90, 160, 3), (0, 0, 220) if index < 18 else (220, 0, 0), dtype=np.uint8))
    writer.release()
    variable = folder / 'variable.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-i', str(constant),
        '-vf', r'setpts=if(lt(N\,12)\,N/(12*TB)\,(12+2*(N-12))/(12*TB))',
        '-fps_mode', 'vfr', '-c:v', 'libx264', str(variable),
    ], check=True, capture_output=True)
    constant.unlink()
    return variable


def test_variable_frame_rate_source_is_cut_from_a_cfr_proxy_on_the_original_clock(footage):
    from clipflow.source import preparation as indexing
    from clipflow.source.inventory import probe_video

    folder, db, _ = footage
    source = _variable_rate_video(folder)
    duration = probe_video(source)['duration_seconds']
    result = indexing.index_source(source, db, workers=2)
    shots = [(s['candidate']['source_start'], s['candidate']['source_end']) for s in result['shots']]
    assert shots[0] == pytest.approx((0.0, 2.0), abs=1 / 12)
    assert shots[-1][0] == pytest.approx(2.0, abs=1 / 12) and shots[-1][1] <= duration
    assert all(Path(s['candidate']['file_path']) == source.resolve() for s in result['shots'])
    (proxy,) = (db.parent / 'proxies').iterdir()
    assert proxy.suffix == '.mp4' and not list((db.parent / 'proxies').glob('*.tmp.mp4'))


def test_cfr_proxy_is_written_once_and_reused(footage, monkeypatch):
    from clipflow.source.scenes.shot_windows import analyze_source_any_rate

    folder, db, _ = footage
    source = _variable_rate_video(folder)
    metadata = {'duration_seconds': 2.75}
    first = analyze_source_any_rate(source, 'variable-id', metadata, db.parent / 'proxies', workers=2)
    encodes = []
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, 'run', lambda args, **kw: encodes.append(args[0]) or real_run(args, **kw))
    again = analyze_source_any_rate(source, 'variable-id', metadata, db.parent / 'proxies', workers=2)
    assert 'ffmpeg' not in encodes
    assert [c.model_dump() for c in again.candidates] == [c.model_dump() for c in first.candidates]


def test_constant_looking_metadata_still_falls_back_to_a_proxy(footage, monkeypatch):
    from fractions import Fraction

    from clipflow.source.scenes import shot_windows

    folder, db, _ = footage
    source = _variable_rate_video(folder)
    monkeypatch.setattr(shot_windows, 'probe_frame_rates', lambda path: (Fraction(12), Fraction(12)))
    measured = shot_windows.analyze_source_any_rate(source, 'variable-id', {'duration_seconds': 2.75},
                                               db.parent / 'proxies', workers=2)
    assert measured.candidates[0].source_end == pytest.approx(2.0, abs=1 / 12)
    assert list((db.parent / 'proxies').glob('*.mp4'))
