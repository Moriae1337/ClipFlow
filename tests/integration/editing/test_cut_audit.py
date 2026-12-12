"""Audit actual trims and adjacent cuts with immutable, source-bound image evidence."""

import json

import cv2
import numpy as np
import pytest

from clipflow.application.editing.library import generate_library_cut
from tests.e2e.test_library_first_cut import library as library


@pytest.fixture
def cut(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["red"])
    add("blue.mp4", (240, 0, 0), ["blue"])
    output = root / "cut"
    assert generate_library_cut(db, audio, output, queries=["red", "blue"], duration=2)["status"] == "planned"
    return root, output


def prepared(cut):
    from clipflow.application.editing.cut_audit import prepare_cut_audit

    root, directory = cut
    result = prepare_cut_audit(directory, root / "audit")
    assert result["status"] == "prepared"
    return root / "audit"


def answer(request, verdict="supported"):
    data = request["storyboard"]
    return json.dumps(
        dict(
            audit_id=data["audit_id"],
            summary="Sampled visual review only",
            clips=[
                dict(clip_index=c["clip_index"], verdict=verdict, reason="Visible sampled evidence")
                for c in data["clips"]
            ],
            transitions=[
                dict(cut_index=c["cut_index"], verdict=verdict, reason="Boundary samples reviewed")
                for c in data["transitions"]
            ],
        )
    )


def test_prepare_exports_exact_trim_and_cut_cards_without_claiming_review(cut):
    from clipflow.application.editing.cut_audit import get_cut_audit_card, get_cut_audit_request

    directory = prepared(cut)
    request = get_cut_audit_request(directory)
    data = request["storyboard"]
    assert len(data["clips"]) == 2 and len(data["transitions"]) == 1
    assert data["availability"]["speech_review"] == "unavailable"
    assert data["scope"] == "sampled frames, not continuous motion or audio review"
    assert all(c["source_id"] and c["shot_id"] and c["sample_times"] for c in data["clips"])
    for c in data["clips"]:
        assert c["source_range"][0] <= min(c["sample_times"]) <= max(c["sample_times"]) < c["source_range"][1]
    assert len(request["scene_cards"]) == 3
    card = get_cut_audit_card(directory, 2)
    image = cv2.imdecode(np.frombuffer(card.image_bytes, np.uint8), cv2.IMREAD_COLOR)
    width = image.shape[1] // 2
    assert image[30:, :width].mean(axis=(0, 1)).argmax() == 2
    assert image[30:, width:].mean(axis=(0, 1)).argmax() == 0
    report = json.loads((directory / "report.json").read_text())
    assert report["overall_verdict"] == "not_reviewed" and report["model_dispatches"] == 0
    assert str(cut[0]) not in json.dumps(data)


def test_saved_response_reviews_all_clips_and_cuts_and_is_idempotent(cut):
    from clipflow.application.editing.cut_audit import get_cut_audit_request, review_cut_audit

    directory = prepared(cut)
    raw = answer(get_cut_audit_request(directory))
    before = (cut[1] / "plan.json").read_bytes()
    assert review_cut_audit(directory, response=raw)["overall_verdict"] == "supported"
    assert review_cut_audit(directory, response=raw)["overall_verdict"] == "supported"
    assert (cut[1] / "plan.json").read_bytes() == before
    assert "supported" in (directory / "review.html").read_text(encoding="utf-8")
    assert "cards/002.jpg" in (directory / "review.html").read_text(encoding="utf-8")


def test_uncertainty_does_not_become_an_approval(cut):
    from clipflow.application.editing.cut_audit import get_cut_audit_request, review_cut_audit

    directory = prepared(cut)
    result = review_cut_audit(directory, response=answer(get_cut_audit_request(directory), "uncertain"))
    assert result["status"] == "reviewed" and result["overall_verdict"] == "needs_review"
    assert result["accepted_automatically"] is False


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a.update(audit_id="0" * 64),
        lambda a: a["clips"].pop(),
        lambda a: a["transitions"].pop(),
        lambda a: a["clips"][0].update(clip_index=9),
        lambda a: a["clips"][0].update(verdict="approved"),
    ],
)
def test_invalid_or_incomplete_response_preserves_unreviewed_state(cut, change):
    from clipflow.application.editing.cut_audit import get_cut_audit_request, review_cut_audit

    directory = prepared(cut)
    raw = json.loads(answer(get_cut_audit_request(directory)))
    change(raw)
    with pytest.raises(ValueError):
        review_cut_audit(directory, response=json.dumps(raw))
    assert json.loads((directory / "report.json").read_text())["overall_verdict"] == "not_reviewed"


@pytest.mark.parametrize("changed", ["source", "image", "plan", "report"])
def test_changed_inputs_or_evidence_are_rejected(cut, changed):
    from clipflow.application.editing.cut_audit import get_cut_audit_request, review_cut_audit

    directory = prepared(cut)
    raw = answer(get_cut_audit_request(directory))
    if changed == "source":
        path = cut[0] / "red.mp4"
    elif changed == "image":
        path = directory / "cards" / "000.jpg"
    else:
        path = cut[1] / f"{changed}.json"
    with path.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError):
        review_cut_audit(directory, response=raw)


def test_model_sees_native_images_and_mutation_after_dispatch_is_blocked(cut):
    from clipflow.application.editing.cut_audit import review_cut_audit

    directory = prepared(cut)

    class Provider:
        name, model = "fake", "audit"

        def generate(self, request):
            assert len(request.scene_cards) == 3
            raw = answer({"storyboard": request.storyboard})
            with (cut[0] / "red.mp4").open("ab") as handle:
                handle.write(b"changed")
            return raw

    with pytest.raises(ValueError):
        review_cut_audit(directory, provider=Provider())
    report = json.loads((directory / "report.json").read_text())
    assert report["overall_verdict"] == "not_reviewed" and report["model_dispatches"] == 1


def test_provenance_mismatch_stops_before_sampling(cut):
    from clipflow.application.editing.cut_audit import prepare_cut_audit

    root, directory = cut
    report = json.loads((directory / "report.json").read_text())
    report["selected"][0]["source_start"] += 0.1
    (directory / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="provenance"):
        prepare_cut_audit(directory, root / "bad")


def test_existing_audit_directory_is_never_overwritten(cut):
    from clipflow.application.editing.cut_audit import prepare_cut_audit

    directory = prepared(cut)
    before = (directory / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_cut_audit(cut[1], directory)
    assert (directory / "report.json").read_bytes() == before


def test_cli_prepare_never_creates_provider(cut, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline operation attempted inference")

    monkeypatch.setattr("http.client.HTTPConnection.connect", forbidden)
    monkeypatch.setattr("http.client.HTTPSConnection.connect", forbidden)
    from clipflow.interfaces.cli import main
    assert (
        main(["audit-library-cut", "--cut-dir", str(cut[1]), "--output-dir", str(cut[0] / "cli-audit")]) == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "prepared"


def test_reading_cards_does_not_rehash_long_sources_but_review_does(cut, monkeypatch):
    from clipflow.application.editing import cut_audit as module

    directory = prepared(cut)
    original = module._digest
    sources = {str(cut[0] / name) for name in ("red.mp4", "blue.mp4", "music.wav")}
    hashed = []

    def digest(path):
        if str(path) in sources:
            hashed.append(str(path))
        return original(path)

    monkeypatch.setattr(module, "_digest", digest)
    request = module.get_cut_audit_request(directory)
    module.get_cut_audit_card(directory, 0)
    assert hashed == [], "Every card view rehashed entire source videos"
    module.review_cut_audit(directory, response=answer(request))
    assert set(hashed) == sources


def test_audit_model_cache_reuses_identical_images_and_context(cut):
    from clipflow.application.editing.cut_audit import prepare_cut_audit, review_cut_audit

    class Provider:
        name, model = "fake", "cached-audit"
        calls = 0

        def generate(self, request):
            self.calls += 1
            return answer({"storyboard": request.storyboard})

    provider = Provider()
    dispatches = []
    for i in range(2):
        directory = cut[0] / f"audit-cache-{i}"
        prepare_cut_audit(cut[1], directory)
        dispatches.append(review_cut_audit(directory, provider=provider)["model_dispatches"])
    assert provider.calls == 1 and dispatches == [1, 0]


def test_image_cannot_escape_audit_directory_via_symlink(cut):
    from clipflow.application.editing.cut_audit import get_cut_audit_card

    directory = prepared(cut)
    image = directory / "cards" / "000.jpg"
    outside = cut[0] / "other.jpg"
    outside.write_bytes(image.read_bytes())
    image.unlink()
    image.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        get_cut_audit_card(directory, 0)


def test_clip_budget_stops_before_sampling(cut, monkeypatch):
    from clipflow.application.editing import cut_audit as module

    path = cut[1] / "plan.json"
    plan = json.loads(path.read_text())
    plan["clips"] = plan["clips"] * 17
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(module, "_sample_clip", lambda c: pytest.fail("budget must stop before decoding"))
    with pytest.raises(ValueError, match="1–32"):
        module.prepare_cut_audit(cut[1], cut[0] / "too-many")


def test_input_manifest_cannot_drop_a_changed_source(cut):
    from clipflow.application.editing.cut_audit import get_cut_audit_request

    directory = prepared(cut)
    path = directory / "evidence.json"
    manifest = json.loads(path.read_text())
    source = str(cut[0] / "red.mp4")
    manifest["files"].pop(source)
    manifest["signatures"].pop(source)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        get_cut_audit_request(directory)


def test_relative_audio_is_rejected_before_reading_it(cut, monkeypatch):
    from clipflow.application.editing import cut_audit as module

    path = cut[1] / "plan.json"
    plan = json.loads(path.read_text())
    plan["music_path"] = "music.wav"
    path.write_text(json.dumps(plan))
    original = module._digest

    def digest(path):
        assert __import__("pathlib").Path(path).is_absolute(), "read relative audio"
        return original(path)

    monkeypatch.setattr(module, "_digest", digest)
    with pytest.raises(ValueError, match="absolute"):
        module.prepare_cut_audit(cut[1], cut[0] / "audit")
