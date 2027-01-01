from pathlib import Path

import numpy as np
import pytest

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams
from clipflow.picture.effects.custom_library import CustomVFXLibrary
from clipflow.picture.effects.custom_runtime import check_custom_vfx
from tests.helpers.library import save, vfx_project


class Controls(VFXParams):
    weights: list[float]


def check(render, frame=None):
    ctx = VFXContext(width=7, height=5, fps=30, frame=3, frame_count=44)
    if frame is None:
        frame = np.full((5, 7, 4), 0.25, np.float32)
    return check_custom_vfx(render, frame, ctx, Controls(weights=[0.5]))


def test_reject_mutation_and_nonrepeatable_scratch_buffer():
    def mutate(frame, ctx, params):
        params.weights.append(1.0)
        return frame

    with pytest.raises(ValueError, match="mutated"):
        check(mutate)

    def overwrite(frame, ctx, params):
        frame.flags.writeable = True
        frame[:] = 0
        return frame

    source = np.ones((5, 7, 4), np.float32)
    with pytest.raises(ValueError, match="mutated"):
        check(overwrite, frame=source)
    assert source.min() == 1
    scratch = np.zeros_like(source)

    def drift(frame, ctx, params):
        scratch[:] += 0.05
        return scratch

    with pytest.raises(ValueError, match="revisiting"):
        check(drift)


project = pytest.fixture(vfx_project)


def test_publish_and_recover_without_importing(project, tmp_path):
    root = tmp_path / "second"
    root.mkdir()
    other = CustomVFXLibrary(root)
    assert not other.list_packages() and not other.list_packages(personal=True)
    assert not (tmp_path / "data").exists()
    local = save(project)
    assert not local["reused"] and save(project)["reused"]
    assert project.list_packages() == ["wave"]
    assert not other.list_packages(personal=True)
    assert Path(local["path"]) == project.root / ".clipflow-library/vfx/custom/wave"
    with pytest.raises(ValueError, match="revision mismatch"):
        project.publish("wave", revision="old")
    remote = project.publish("wave", revision=local["revision"])
    assert not remote["reused"] and project.publish("wave", revision=local["revision"])["reused"]
    assert Path(remote["path"]) == tmp_path / "data/library/effects/vfx/custom/wave"
    assert not other.list_packages() and other.list_packages(personal=True) == ["wave"]
    assert {p.name for p in Path(remote["path"]).iterdir()} == {"effect.py", "preview.mp4", "manifest.json"}
    (Path(local["path"]) / "effect.py").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        project.publish("wave", revision=local["revision"])
    found = other.inspect("wave", personal=True)
    assert found["revision"] == local["revision"] and found["name"] == "Wave"
    for name in ("sample.py", "demo.mp4"):
        (root / name).write_bytes((project.root / name).read_bytes())
    reused = save(other, "alias")
    assert reused["reused"] and reused["slug"] == "wave"
    assert other.inspect("wave")["revision"] == local["revision"]


def test_no_overwrite_or_workspace_escape(project, tmp_path):
    with pytest.raises(ValueError, match="workspace"):
        save(project, source=tmp_path / "external.py")
    initial = save(project)
    with pytest.raises(ValueError, match="another revision"):
        save(project, name="Changed")
    assert project.inspect("wave")["revision"] == initial["revision"]
    (Path(initial["path"]) / "preview.mp4").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        project.inspect("wave")


def test_saved_effects_prefer_the_project_copy_and_skip_damaged_ones(project):
    revision = save(project)["revision"]
    project.publish("wave", revision=revision)
    found, damaged = project.effects()
    assert found["python:" + revision]["scope"] == "project" and len(found) == 1 and not damaged
    assert b"def render" in project.effect_source("python:" + revision)
    (project.root / ".clipflow-library/vfx/custom/wave/manifest.json").write_text("{}")
    found, damaged = project.effects()
    assert found["python:" + revision]["scope"] == "personal" and damaged == 1
    with pytest.raises(ValueError, match="Unknown"):
        project.effect_source("python:" + "0" * 64)
