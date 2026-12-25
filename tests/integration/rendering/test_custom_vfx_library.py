"""Verify workspace isolation and explicit promotion of Python VFX packages."""

import json
import runpy
from pathlib import Path

import av
import numpy as np
import pytest

from clipflow.core.contracts.effects.custom_vfx import VFXParams
from clipflow.picture.effects.python.python_library import CustomVFXLibrary


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_LIBRARY_DIR", raising=False)
    monkeypatch.setenv("CLIPFLOW_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "first"
    root.mkdir()
    (root / "sample.py").write_text(
        "raise RuntimeError('Do not import this module')\ndef render(frame, ctx, params): return frame\n"
    )
    with av.open(str(root / "demo.mp4"), "w") as movie:
        stream = movie.add_stream("libx264", rate=30)
        stream.width, stream.height = 64, 32
        image = av.VideoFrame.from_ndarray(np.zeros((32, 64, 3), np.uint8), format="rgb24")
        movie.mux(stream.encode(image))
        movie.mux(stream.encode())
    return CustomVFXLibrary(root)


def save(library, slug="wave", **overrides):
    args = dict(
        source="sample.py", preview="demo.mp4", name=" Wave ", description="Grid ripple", tags=["grid"]
    )
    return library.save(slug, **(args | overrides))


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


def test_local_without_personal_root_and_override(project, tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_DATA_DIR")
    receipt = save(project)
    assert project.list_packages(personal=True) == []
    with pytest.raises(ValueError, match="CLIPFLOW_LIBRARY_DIR"):
        project.publish("wave", revision=receipt["revision"])
    monkeypatch.setenv("CLIPFLOW_LIBRARY_DIR", str(tmp_path / "alt"))
    output = project.publish("wave", revision=receipt["revision"])
    assert Path(output["path"]) == tmp_path / "alt/effects/vfx/custom/wave"


def test_invalid_source_and_preview_leave_no_package(project):
    (project.root / "invalid.py").write_text("x = 1")
    with pytest.raises(ValueError, match="render"):
        save(project, source="invalid.py")
    (project.root / "demo.mp4").write_bytes(b"broken")
    with pytest.raises(av.error.InvalidDataError):
        save(project)
    assert project.list_packages() == []


@pytest.fixture
def bound(project):
    from clipflow.sdk import EditSources

    source = project.root / "sample.py"
    source.write_text(
        "def render(frame, ctx, params):\n"
        "    out = frame.copy()\n"
        "    out[..., 0] = out[..., 3] * ctx.progress\n"
        "    return out\n"
    )
    fn = runpy.run_path(str(source))["render"]
    key = "python:" + save(project)["revision"]
    entry = project.root / "entry.py"
    entry.write_text("pass")
    recorder = EditSources(project.root, entry, fps=30)
    return recorder, recorder.python_effect(key, fn, VFXParams()), key, fn


def test_python_shot_clock_and_archive(project, bound):

    edit, effect, key, fn = bound
    source = np.ones((13, 21, 4), np.float32)
    for frame in (8, 13):
        assert effect.apply(source, frame, name="ink", start_frame=9, frame_count=4) is source
    assert not edit.cues
    for i in (2, 0, 3, 2, 1):
        result = effect.apply(source, 9 + i, name="ink", start_frame=9, frame_count=4)
        assert np.all(result[..., 0] == i / 4)
    assert len(edit.cues) == 1 and source.min() == 1
    with pytest.raises(ValueError, match="distinct name"):
        effect.apply(source, 10, name="ink", start_frame=9, frame_count=5)
    (project.root / "sample.py").write_text("pass")
    with pytest.raises(ValueError, match="source revision"):
        edit.python_effect(key, fn, VFXParams())
    receipt = edit.finish("demo.mp4")
    result = json.loads((project.root / receipt["manifest"]).read_bytes())
    (cue,) = result["effects"]
    assert cue["python_id"] == key and cue["role"] == "shot"
    assert result["sources"][1]["sha256"] == cue["source_sha256"]
    assert b"ctx.progress" in (project.root / result["sources"][1]["snapshot"]).read_bytes()


@pytest.mark.parametrize("role", ["outgoing", "post"])
def test_python_transition_handles_and_order(project, bound, role):
    from clipflow.core.contracts.effects.transition import Transition
    from clipflow.picture.rendering.compositor import render_transition_frame

    edit, effect, _, _ = bound
    step = Transition(
        mode="over",
        surface={"kind": "slide"},
        wipe={"kind": "iris_wipe"},
        after_clip=2,
        duration_frames=8,
        shortage="hold",
        post={"effects": [{"kind": "flash", "mix": 0.25}]},
    )
    window = step.window(left_start=0, left_end=11, right_start=11, right_end=21)
    base = np.ones((19, 31, 4), np.float32)
    seen = []

    def read(index, position):
        seen.append((index, position))
        return base

    changes = 0
    for i in range(8):
        frame = window.start + i
        actual = effect.transition(step, window, frame, read, name="test", role=role)
        assert seen[-2:] == [(2, min(frame, 10)), (3, max(frame, 11))]
        changed = base.copy()
        changed[..., 0] = i / 8
        layers = [changed if role == "outgoing" else base, changed if role == "incoming" else base]
        expected = render_transition_frame(
            step, window, frame, lambda idx, pos, layers=layers: layers[idx - 2]
        )
        if role == "post":
            expected[..., 0] = i / 8
        np.testing.assert_array_equal(actual, expected)
        changes += int(np.any(actual[..., 0] < 1))
    assert changes and len(edit.cues) == 1
    cue = next(iter(edit.cues.values()))
    assert cue.role == role and cue.window["cut"] == 11 and cue.start_frame == window.start
    assert Transition.model_validate(cue.transition) == step
    with pytest.raises(ValueError, match="outside"):
        effect.transition(step, window, window.end, read, name="out", role=role)


def test_python_cut_does_not_touch_inactive_input(bound):
    from clipflow.core.contracts.effects.transition import Transition

    edit, effect, _, _ = bound
    step = Transition(after_clip=0, duration_frames=4)
    window = step.window(left_start=0, left_end=8, right_start=8, right_end=16)
    layer = np.ones((4, 9, 4), np.float32)
    out = effect.transition(step, window, 6, lambda i, p: layer, name="later", role="incoming")
    np.testing.assert_array_equal(out, layer)
    assert not edit.cues
    with pytest.raises(ValueError, match="outgoing"):
        effect.transition(step, window, 8, lambda i, p: layer, name="bad", role="both")


def test_python_save_visual_match_and_reuse(project):
    source = project.root / "sample.py"
    source.write_text(
        "def render(frame, ctx, params):\n    out = frame.copy()\n    out[..., :3] = frame[..., 3:] - frame[..., :3]\n    return out\n"
    )

    def probe(slug):
        return save(project, slug, render=runpy.run_path(str(source))["render"], params=VFXParams())

    first = probe("negative")
    assert first["duplicate_check"]["compared"] >= 138
    assert first["duplicate_check"]["status"] == "review"
    assert any(row["pixel_match"] for row in first["duplicate_check"]["candidates"])
    alias = save(project, "alias")
    assert alias["reused"] and alias["slug"] == "negative"
    assert project.list_packages() == ["negative"]
    source.write_text(source.read_text().replace("out", "result"))
    other = probe("alternate")
    assert any(
        row["id"] == "python:" + first["revision"] and row["pixel_match"]
        for row in other["duplicate_check"]["candidates"]
    )
    assert not other["reused"]


def test_source_only_and_explicit_variant(project):
    first = save(project)
    assert first["duplicate_check"]["status"] == "source_only"
    variant = save(project, "variant", keep_variant=True)
    assert variant["duplicate_check"]["same_source"] == ["python:" + first["revision"]]
    with pytest.raises(ValueError, match="trusted render"):
        save(project, "invalid", params=VFXParams())


def test_new_packages_are_stable_across_line_endings(project):
    source = project.root / "sample.py"
    lf = source.read_bytes().replace(b"\r\n", b"\n")
    source.write_bytes(lf.replace(b"\n", b"\r\n"))
    first = save(project)
    stored = Path(first["path"]) / "effect.py"
    assert stored.read_bytes() == lf
    stored.write_bytes(lf[:-1] + b"\r\n")
    source.write_bytes(lf)
    assert save(project)["revision"] == first["revision"]
    assert save(project, "alias")["slug"] == "wave"
    published = project.publish("wave", revision=first["revision"])
    assert (Path(published["path"]) / "effect.py").read_bytes() == lf
    for damaged in [lf[:-1], lf + b"\n", lf.replace(b"return", b" return"), lf + b"# edited\n"]:
        stored.write_bytes(damaged)
        with pytest.raises(ValueError, match="package changed"):
            project.inspect("wave")


@pytest.mark.parametrize("style", ["crlf"])
def test_legacy_source_recovery_preserves_pinned_revision(project, style):
    from hashlib import sha256

    from clipflow.core.files import digest_json

    folder = Path(save(project)["path"])
    source = folder / "effect.py"
    lf = source.read_bytes()
    crlf = lf.replace(b"\n", b"\r\n")
    original = {"crlf": crlf, "last_crlf": lf[:-1] + b"\r\n", "last_lf": crlf[:-2] + b"\n"}[style]
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    del manifest["revision"]
    manifest["source_sha256"] = sha256(original).hexdigest()
    manifest["revision"] = revision = digest_json(manifest)
    path.write_text(json.dumps(manifest))
    assert project.verified_source("wave", revision) == original
    assert save(project)["revision"] == revision
    assert save(project, "alias")["slug"] == "wave"
    published = project.publish("wave", revision=revision)
    remote = Path(published["path"])
    assert (remote / "effect.py").read_bytes() == original
    (remote / "effect.py").write_bytes(lf)
    assert project.inspect("wave", personal=True)["revision"] == revision
    (remote / "preview.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="package changed"):
        project.inspect("wave", personal=True)
