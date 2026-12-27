"""Offline source indexing reuses any complete catalog analysis and cuts new sources by windows."""

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.source import preparation
from clipflow.source.catalog.catalog_cache import fingerprint_source
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.scenes.shot_windows import window_version


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(preparation, "_recognize_early", lambda *_: None)
    monkeypatch.setattr(preparation, "ensure_transcript", lambda *_: 0)


def test_existing_window_analysis_is_reused_without_decoding(tmp_path, monkeypatch):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=2)
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        source_id = catalog.import_source(source, [candidate], analysis_version=window_version())
        before = catalog.get_analysis(source_id)
    monkeypatch.setattr(preparation, "analyze_source_any_rate", lambda *a, **kw: pytest.fail("Source re-cut"))
    with monkeypatch.context() as patch:
        patch.setattr(SourceCatalog, "get_analysis", lambda *args: pytest.fail("Loaded all motion samples"))
        assert preparation.prepare_source(source, path)["shots"] == 1
    with SourceCatalog(path) as catalog:
        assert catalog.get_analysis(source_id) == before


def test_source_changed_during_analysis_is_not_published(tmp_path, monkeypatch):
    from clipflow.core.contracts.media import SourceAnalysis

    source = tmp_path / "source.mp4"
    source.write_bytes(b"before")
    digest = fingerprint_source(source)

    def analyze(*args, **kwargs):
        source.write_bytes(b"after!")
        return SourceAnalysis([CandidateSegment(asset_id="source", file_path=str(source),
                              source_start=0, source_end=2)], [], complete=False)

    monkeypatch.setattr(preparation, "probe_video", lambda path: {"duration_seconds": 2.0})
    monkeypatch.setattr(preparation, "analyze_source_any_rate", analyze)
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="changed"):
        preparation.prepare_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_analysis(digest) is None


def test_catalog_destination_cannot_be_source(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"keep original")
    with pytest.raises(ValueError, match="source"):
        preparation.prepare_source(source, source)
    assert source.read_bytes() == b"keep original"


def test_truncated_detector_cannot_publish_even_with_complete_shot(tmp_path, monkeypatch):
    from clipflow.core.contracts.media import SourceAnalysis, SourceMotionProfile

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="source", file_path=str(source), source_start=0, source_end=1)
    profile = SourceMotionProfile(0, 1, 30, (), True)
    monkeypatch.setattr(preparation, "probe_video", lambda path: {"duration_seconds": 1.0})
    monkeypatch.setattr(preparation, "analyze_source_any_rate", lambda *args, **kwargs:
                        SourceAnalysis([candidate], [profile], complete=False))
    path = tmp_path / "catalog.sqlite3"
    with pytest.raises(ValueError, match="Incomplete"):
        preparation.prepare_source(source, path)
    with SourceCatalog(path) as catalog:
        assert catalog.get_analysis(fingerprint_source(source)) is None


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


def test_window_analysis_is_published_once_and_reused(footage, monkeypatch):
    _, db, make = footage
    source = make('direct.mp4', 36, cuts=(12, 24))
    assert preparation.prepare_source(source, db)["shots"] == 3
    with SourceCatalog(db) as catalog:
        found = catalog.get_analysis(fingerprint_source(source))
    assert found['analysis_version'].startswith('source-window-v1-')
    assert len(found['shots']) == 3
    monkeypatch.setattr(preparation, 'analyze_source_any_rate', lambda *a, **kw: pytest.fail('Source re-cut'))
    assert preparation.prepare_source(source, db)["shots"] == 3


def _variable_rate_video(folder):
    """Red until 2.0 s then blue; frames after 1 s are spaced twice as far apart."""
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
    from clipflow.source.inventory import probe_video

    folder, db, _ = footage
    source = _variable_rate_video(folder)
    duration = probe_video(source)['duration_seconds']
    preparation.prepare_source(source, db)
    with SourceCatalog(db) as catalog:
        result = catalog.get_analysis(fingerprint_source(source))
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
