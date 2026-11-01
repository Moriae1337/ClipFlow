"""Refinement separates decoded evidence from source-window decisions."""

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path

from clipflow.scenes.refinement import engine, inspection


def test_refinement_public_signatures_are_unchanged():
    expected = json.loads(
        (Path(__file__).parent / "fixtures" / "refinement_refactor_contract.json").read_text(encoding="utf-8")
    )
    operations = (
        engine.SelectedShotRefiner,
        engine.SelectedShotRefiner.refine,
        engine.prepare_selected_shots,
        engine.refine_selected_shots,
        inspection.inspect_visual_sources,
    )
    assert {operation.__qualname__: str(inspect.signature(operation)) for operation in operations} == expected


def test_inspector_owns_decoding_and_evidence():
    from clipflow.scenes.adapters.inspection import SelectedSceneInspector

    refiner = engine.SelectedShotRefiner([])
    assert type(refiner._inspection) is SelectedSceneInspector
    assert refiner._inspection.stats is refiner.stats
    assert not hasattr(engine.SelectedShotRefiner, "_scan_shot_frames")
    assert not hasattr(engine.SelectedShotRefiner, "_capture")
    tree = ast.parse(Path(engine.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Attribute) and node.attr == "VideoCapture" for node in ast.walk(tree))


def test_selection_imports_without_video_adapters():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc, sys
class BlockVideo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cv2' or fullname.startswith('clipflow.scenes.adapters'):
            raise AssertionError('Unexpected video dependency: ' + fullname)
sys.meta_path.insert(0, BlockVideo())
from clipflow.scenes.refinement.selection import nearby_candidate_ids, select_source_range
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_nearby_candidates_exclude_used_short_and_foreign_scenes_and_keep_ties():
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes.refinement.selection import nearby_candidate_ids

    candidates = [
        CandidateSegment(asset_id="v", file_path=path, source_start=start, source_end=end)
        for path, start, end in [
            ("same", 10, 13),
            ("same", 10, 13),
            ("same", 9, 12),
            ("same", 11, 14),
            ("other", 10, 13),
            ("same", 10, 10.5),
            ("same", 1000, 1003),
        ]
    ]
    assert nearby_candidate_ids(candidates, 0, 1, {0, 1}) == [2, 3]
