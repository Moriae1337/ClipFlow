"""Regression checks for local revisions, review evidence and media processing."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from clipflow import sdk
from clipflow.agent import edit_workflow as flow
from clipflow.agent.jobs import EditJobs
from clipflow.core.contracts.sound.speech import AUDIO_SAMPLE_RATE
from clipflow.core.workspace import Workspace
from clipflow.editing.project import iteration
from clipflow.editing.review import review_memory as memory
from clipflow.picture.rendering.raster.blend import blend_source
from clipflow.picture.segmentation.sam2_backend import SamSegmenter
from clipflow.sound import sound_timeline as audio_timeline
from clipflow.sound import source_effects as effects


def test_refinement_preserves_ranking():
    sam = object.__new__(SamSegmenter)
    sam.predictor = Mock()
    full = np.ones((4, 5), dtype=bool)
    target = full.copy()
    target[:, 3:] = False
    sam.predictor.predict.side_effect = [([full], [1], None), ([target], [0.8], None)] * 2
    prompts = dict(positive=((1, 1),), negative=((4, 1),))
    first = sam.segment(np.zeros((4, 5, 3), np.uint8), (0, 0, 3, 4), ranked=True, **prompts)
    np.testing.assert_array_equal(first, target * 255)
    np.testing.assert_array_equal(sam.refine(**prompts), first)
    sam.predictor.set_image.assert_called_once()


@pytest.mark.parametrize("band,dem,choice", [(2, 15, "bandit")])
def test_adaptive_voice_gaps(tmp_path, monkeypatch, band, dem, choice):
    (tmp_path / "source.mp4").touch()
    rate = AUDIO_SAMPLE_RATE
    monkeypatch.setattr(effects, "read_audio", lambda *args: np.full((rate, 2), 0.1, np.float32))

    def infer(ws, name, samples, **kwargs):
        samples[:(band if name == "bandit" else dem) * (rate // 20)] = 0
        return {"speech" if name == "bandit" else "demucs_vocals": samples}

    monkeypatch.setattr(audio_timeline, "_infer", infer)
    result = audio_timeline.separate_audio(Workspace(tmp_path), "source.mp4", 0, 1, "adaptive")
    assert result["selected_model"] == choice
    assert result["weak_blocks_50ms"] == {"speech": band, "demucs_vocals": dem}


def test_grade_replacement_includes_removed_and_nested_ranges(tmp_path, monkeypatch):
    from clipflow.core.contracts.project import Adjustment

    plan = SimpleNamespace(edit=SimpleNamespace(transitions=[]), animation=[],
                           adjustments=[Adjustment(start=8, end=24)], fps=24)
    plan.model_copy = lambda update: SimpleNamespace(**update)
    monkeypatch.setattr(iteration, "load_project_plan", lambda *args: plan)
    monkeypatch.setattr(iteration, "project_spans", lambda original: ([], 36))
    monkeypatch.setattr(iteration, "render_project", Mock())
    request = iteration.Changes(plan="plan.json", adjustments=[dict(start=10, end=12), dict(start=30)], handles=1)
    assert iteration.changed_ranges(Workspace(tmp_path), request)["ranges"] == [[7, 25], [29, 36]]
    request.adjustments = []
    assert iteration.changed_ranges(Workspace(tmp_path), request)["ranges"] == [[7, 25]]


def test_batch_checks_one_revision(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"render")
    run = "a" * 32
    with memory.open_history(ws) as db:
        flow._load_run(db, run)
        flow._save_run(db, run, None, flow._new_state(run, path.name, flow.file_digest(path), ["review"]))
    digest = Mock(wraps=flow.file_digest)
    monkeypatch.setattr(flow, "file_digest", digest)
    batch = [(ws, run, path, flow.frame_signature(path), [i], [i, i + 1]) for i in (1, 3)]
    flow.record_sample_batch(batch)
    digest.assert_called_once_with(path)
    with memory.open_history(ws) as db:
        state = json.loads(flow._load_run(db, run)["state"])
    assert state["sampled_frames"] == [1, 3]
    assert state["audio_windows"] == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="one run"):
        flow.record_sample_batch(batch + [(ws, "b" * 32, *batch[0][2:])])


def test_lost_catalog_restarts_preparation(tmp_path, monkeypatch):
    from clipflow.source import preparation

    (tmp_path / "clip.mp4").touch()
    catalog = tmp_path / "catalog.db"
    monkeypatch.setattr(Workspace, "catalog", lambda *args: catalog)

    def prepare(source, path):
        path.touch()
        return {"shots": 1, "lines": 0}

    worker = Mock(side_effect=prepare)
    monkeypatch.setattr(preparation, "prepare_source", worker)
    jobs = EditJobs(Workspace(tmp_path))
    try:
        for step in range(3):
            if step == 2:
                catalog.rename(tmp_path / "old.db")
            report = jobs.prepare_source("clip.mp4", wait_seconds=5)
            assert report["state"] == "done" and "_catalog_id" not in report
            assert catalog.exists()
        assert worker.call_count == 2
    finally:
        jobs.close()


def test_sdk_preserves_media_and_reports_errors():
    parts = [SimpleNamespace(type="text", text='{"ok":true}'), SimpleNamespace(type="image")]
    result = SimpleNamespace(content=parts, isError=False)
    session = SimpleNamespace(call_tool=AsyncMock(return_value=result))
    reply = asyncio.run(sdk.call_edit(session, "review_edit", action="sync"))
    assert reply.reports == ({"ok": True},) and reply.media == (parts[1],)
    result.isError = True
    with pytest.raises(RuntimeError, match="review_edit"):
        asyncio.run(sdk.call_edit(session, "review_edit"))


@pytest.mark.parametrize("space", ["bt709"])
def test_sparse_blend_matches_dense_crop(space):
    base = np.full((130, 12, 4), 0.25, np.float32)
    base[..., 3] = 1
    top = base.copy()
    top[:, :3] = top[:, 9:] = 0
    expected = blend_source(base, base, "screen", 0.8, space)
    expected[:, :3] = expected[:, 9:] = 0
    np.testing.assert_array_equal(blend_source(base, top, "screen", 0.8, space), expected)
