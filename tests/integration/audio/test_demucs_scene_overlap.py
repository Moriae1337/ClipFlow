"""Selected-scene evidence overlaps isolation while editorial decisions stay ordered."""

from dataclasses import asdict

import pytest


def test_early_evidence_is_reused_and_matches_serial_decisions(monkeypatch):
    from clipflow.scenes.refinement import engine as refine
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures, plan

    instances = captures(monkeypatch)
    scenes = candidates()
    serial, serial_plan = refine.SelectedShotRefiner(scenes), plan()
    try:
        serial.refine(serial_plan, [0, 1, 0, 2], parallel=False)
    finally:
        serial.close()
    evidence = refine.prepare_selected_shots(scenes, [0, 1, 0, 2], scene_workers=1)
    assert evidence.stats.inspected_scenes == 3 and not evidence._inspection.captures
    count = len(instances)
    edit = plan()
    refine.refine_selected_shots(edit, scenes, [0, 1, 0, 2], prepared=evidence, scene_workers=1)
    assert len(instances) == count, "selected scenes were decoded again"
    assert edit == serial_plan and evidence.decisions == serial.decisions
    assert asdict(evidence.stats) == asdict(serial.stats)
    assert all(instance.releases == 1 for instance in instances)


def test_prepared_decode_failure_is_not_retried_before_its_clip(monkeypatch):
    from clipflow.scenes.refinement import engine as refine
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures, plan

    instances = captures(monkeypatch, failure=ValueError("decode failed"))
    scenes = candidates()
    evidence = refine.prepare_selected_shots(scenes, [1, 1, 2], scene_workers=1)
    assert evidence.stats.inspected_scenes == 2
    refine.refine_selected_shots(plan(), scenes, [1, 1, 2], prepared=evidence, scene_workers=2)
    assert evidence.stats.inspected_scenes == 3
    assert evidence.stats.inspection_errors == 2
    assert all(instance.releases == 1 for instance in instances)


def test_preparation_infrastructure_errors_replay_at_refinement_boundary(monkeypatch):
    from clipflow.scenes.refinement import engine as refine
    from tests.integration.scenes.test_refinement_concurrency import candidates, plan

    scenes = candidates()
    error = ValueError("inspection pool failed")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(refine.SelectedShotRefiner, "_prepare", fail)
    evidence = refine.prepare_selected_shots(scenes, [0, 1])
    edit = plan()
    before = [vars(clip).copy() for clip in edit.clips]
    assert refine.refine_selected_shots(edit, scenes, [0, 1], prepared=evidence) is edit
    assert [vars(clip) for clip in edit.clips] == before
    assert evidence.stats.inspection_errors == 1


def test_prepared_evidence_cannot_be_applied_to_a_different_candidate_sequence(monkeypatch):
    from clipflow.scenes.refinement import engine as refine
    from tests.integration.scenes.test_refinement_concurrency import candidates, captures, plan

    captures(monkeypatch)
    evidence = refine.prepare_selected_shots(candidates(), [0], scene_workers=1)
    with pytest.raises(ValueError, match="different candidate sequence"):
        refine.refine_selected_shots(plan(), candidates(), [0], prepared=evidence)
