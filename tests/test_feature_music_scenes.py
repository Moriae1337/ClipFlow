"""Feature ownership checks with fake sources and providers only."""

import hashlib
import importlib
import json
import subprocess
import sys

import pytest


ALIASES = {
    "clipflow.scenes.reviews": "clipflow.scenes.reviews",
    "clipflow.scenes.reviews": "clipflow.scenes.reviews",
}


def test_values_and_policies_import_without_media_or_provider_adapters():
    code = '''
import importlib.abc, sys
class BlockMedia(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'cv2', 'librosa', 'scenedetect', 'PIL'} or fullname.startswith(('clipflow.scenes.adapters', 'clipflow.planning.adapters')):
            raise AssertionError('Heavy import: ' + fullname)
sys.meta_path.insert(0, BlockMedia())
from clipflow.music import CutGrid
from clipflow.scenes import SceneCard, SceneDescription, SceneDescriptionBatch
from clipflow.scenes.refinement.edge_cleanup import SceneEdgeRefiner
from clipflow.scenes.refinement.motion_window import MotionProfile, TemporalWindowSelector
from clipflow.scenes.refinement.shot_bounds import calculate_color_similarity
from clipflow.scenes.vlm.descriptions import SceneDescriber
assert SceneDescriptionBatch.model_json_schema()['additionalProperties'] is False
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("old,new", ALIASES.items())
def test_legacy_modules_are_the_canonical_module_objects(old, new):
    assert importlib.import_module(old) is importlib.import_module(new)


def test_description_schema_matches_original_classes():
    from clipflow.scenes.models import SceneDescription, SceneDescriptionBatch
    # Captured from the pre-migration schemas, independent of ignored scratch files.
    expected = {
        SceneDescription: "1aa853d633fdbed1d29e2249089e85af76f4eb2b649d9830b72f782d9b7df342",
        SceneDescriptionBatch: "631e478d515a63ba27b2ec3a4496a3de63548ae965ec5348a98b92338798e5e0",
    }
    for model, digest in expected.items():
        schema = json.dumps(model.model_json_schema(), sort_keys=True).encode()
        assert hashlib.sha256(schema).hexdigest() == digest


def test_grid_retains_absolute_music_axis_and_final_reserve():
    from clipflow.music import CutGrid
    from clipflow.music.models import PacingSpan
    from clipflow.music.pacing import select_cut_points
    from clipflow.contracts.music import BeatPoint, MusicAnalysis
    music = MusicAnalysis(file_path="fake.wav", duration=30, bpm=120, best_start=10, best_end=13,
                          beats=[BeatPoint(time=t) for t in (10, 10.5, 11, 11.5, 12, 12.5)])
    spans = (PacingSpan(10, 13, "measured", 1, 0, "test model intention"),)
    points = select_cut_points(music, spans, .35, .8)
    grid = CutGrid(points, .35, .8, spans)
    assert grid.points[0].time == 10
    assert grid.points[-1].time == 13
    durations = [b.time - a.time for a, b in zip(grid.points, grid.points[1:])]
    assert min(durations) >= .35
    assert durations[-1] >= .8
    assert sum(durations) == pytest.approx(3)


def test_description_workflow_uses_fake_provider_and_warm_cache():
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes.vlm.descriptions import SceneDescriber
    from clipflow.scenes.models import SceneCard
    class Cache:
        entries = {}
        def read_description(self, key):
            return self.entries.get(key)
        def write_description(self, key, value):
            self.entries[key] = value
    class Provider:
        name, model = "fake", "fake-model"
        requests = []
        def generate(self, request):
            self.requests.append(request)
            return json.dumps({"descriptions": [{"scene_id": card.candidate_index, "subject": "Object",
                "action": "No visible motion", "final_visible_state": "Object remains visible",
                "action_completion": "uncertain", "uncertainty": "Sampled stills"} for card in request.scene_cards]})
    provider = Provider()
    service = SceneDescriber(provider, cache=Cache())
    candidates = [CandidateSegment(asset_id="a", file_path="fake.mp4", source_start=1, source_end=3)]
    cards = [SceneCard(0, b"fake-card", "image/jpeg")]
    first = service.describe(candidates, cards)
    assert service.describe(candidates, cards) == first
    assert len(provider.requests) == 1
    assert provider.requests[0].storyboard["scenes"][0]["scene_id"] == 0


def test_review_prepares_artifacts_with_fake_cards_and_cache(tmp_path, monkeypatch):
    from clipflow.contracts.media import CandidateSegment
    from clipflow.scenes.models import SceneCard
    from clipflow.scenes import reviews
    source = tmp_path / "fake.mp4"
    source.write_bytes(b"fake source")
    candidates = [CandidateSegment(asset_id="a", file_path=str(source), source_start=i, source_end=i + 1) for i in range(3)]
    class Cache:
        def candidates_for(self, path, asset_id):
            return candidates
        def cards_for(self, selected):
            return [SceneCard(i, b"fake image", "image/jpeg") for i in range(len(selected))]
    index = reviews.export_scene_description_review(source, tmp_path / "review", Cache(), limit=1, sampling="three")
    payload = json.loads((index.parent / "descriptions.json").read_text())
    assert payload["status"] == "prepared_only"
    assert payload["scenes"][0]["candidate_index"] == 1
    assert payload["scenes"][0]["source_start"] == 1
    assert index.is_file()


