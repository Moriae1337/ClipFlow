import json
from pathlib import Path

import pytest

from clipflow.core.workspace import Workspace
from clipflow.picture.animation.cut import Placement, bind_cut
from clipflow.picture.animation.snapshots import animate_cut, load_animation


@pytest.fixture
def cut(tmp_path, monkeypatch):
    (tmp_path / "cut.mp4").touch()
    data = {"music_path": "song.wav", "music_start": 12, "music_end": 13, "clips": [
        {"asset_path": "one.mp4", "timeline_start": 12.02, "timeline_end": 12.37,
         "source_start": 3, "source_end": 3.35},
        {"asset_path": "two.mp4", "timeline_start": 12.5, "timeline_end": 13,
         "source_start": 3, "source_end": 4, "speed": 2}]}
    (tmp_path / "cut.edit_plan.json").write_text(json.dumps(data))
    monkeypatch.setattr("clipflow.picture.rendering.animation_video.probe_stream",
                        lambda path: {"nb_frames": "30", "avg_frame_rate": "30/1"})
    return Workspace(tmp_path)


def test_shot_boundaries(cut):
    local = Placement(clips=[0, 1], effects=[{"id": "cool", "kind": "grade", "params": {"saturation": .2}}])
    result = animate_cut(cut, "cut.mp4", "cut.edit_plan.json", [local], 30)
    plan = load_animation(cut, result["path"])
    assert local.effects[0].end is None
    assert result["order"] == ["c0_cool", "c1_cool"]
    assert [s["start"] for s in result["shots"]] == [1, 15]
    assert [i for i in range(30) if plan.sample(i)] == [*range(1, 11), *range(15, 30)]
    assert plan.sample(29)[0]["progress"] == pytest.approx(14 / 15)
    assert Path(result["path"]).is_file()
    path = cut.root / "cut.edit_plan.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Rebind"):
        load_animation(cut, result["path"])


def test_rejects_disagreement(cut, monkeypatch):
    with pytest.raises(ValueError, match="matching"):
        bind_cut(cut, "cut.mp4", "cut.edit_plan.json", [], 24)
    with pytest.raises(ValueError, match="exceeds"):
        bind_cut(cut, "cut.mp4", "cut.edit_plan.json", [
            Placement(clips=[0], effects=[{"kind": "flash", "id": "hit", "end": 11}])], 30)
    monkeypatch.setattr("clipflow.picture.rendering.animation_video.probe_stream",
                        lambda path: {"nb_frames": "29", "avg_frame_rate": "30/1"})
    with pytest.raises(ValueError, match="matching"):
        bind_cut(cut, "cut.mp4", "cut.edit_plan.json", [], 30)
