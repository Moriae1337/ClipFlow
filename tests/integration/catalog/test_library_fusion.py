"""A global editorial proposal is evidence-bound and constrained before publication."""

import copy
import json

import cv2
import pytest

from clipflow.application.editing.library import generate_library_cut
from tests.e2e.test_library_first_cut import library as library


class Provider:
    name, model = "fake", "library-director"

    def __init__(self, change=None):
        self.calls = 0
        self.change = change

    def generate(self, request):
        self.calls += 1
        data = request.storyboard
        assert not request.scene_cards
        assert len({c["source_id"] for c in data["candidates"]}) >= 2
        clips = [
            dict(
                shot_id=c["shot_id"],
                duration_seconds=1,
                purpose="Supported scene",
                transition_reason="Establish then resolve",
            )
            for c in reversed(data["candidates"])
        ]
        response = dict(
            context_id=data["context_id"], status="ready", summary="A coherent two-shot edit", clips=clips
        )
        if self.change:
            self.change(response)
        return json.dumps(response)


def seed(library):
    root, db, audio, add = library
    add("red.mp4", (0, 0, 240), ["red person"])
    add("blue.mp4", (240, 0, 0), ["blue person"])
    return root, db, audio


def test_prepare_context_is_bounded_provenanced_and_has_no_model_dispatch(library):
    root, db, audio = seed(library)
    result = generate_library_cut(
        db,
        audio,
        root / "prepared",
        queries=["red", "blue"],
        duration=2,
        prepare_fusion=True,
        brief="Introduce and close",
    )
    assert result["status"] == "prepared"
    context = json.loads((root / "prepared" / "context.json").read_text())
    assert len(context["candidates"]) == 2
    assert context["availability"]["transcript"] == "unavailable"
    assert context["availability"]["actual_trim_visual_audit"] == "not_performed"
    assert context["brief"] == "Introduce and close"
    assert all(c["analysis_id"] and c["description_key"] and c["safe_span"] for c in context["candidates"])
    assert str(root) not in json.dumps(context)
    assert not (root / "prepared" / "plan.json").exists()
    report = json.loads((root / "prepared" / "report.json").read_text())
    assert report["model_dispatches"] == 0


def test_global_order_survives_timing_and_real_render(library):
    root, db, audio = seed(library)
    provider = Provider()
    result = generate_library_cut(
        db,
        audio,
        root / "directed",
        queries=["red", "blue"],
        duration=2,
        fusion_provider=provider,
        render=True,
    )
    assert result["status"] == "rendered"
    report = json.loads((root / "directed" / "report.json").read_text())
    context = json.loads((root / "directed" / "context.json").read_text())
    assert [c["shot_id"] for c in report["selected"]] == [
        c["shot_id"] for c in reversed(context["candidates"])
    ]
    assert all(c["editorial_purpose"] and c["transition_reason"] for c in report["selected"])
    assert report["model_dispatches"] == provider.calls == 1
    capture = cv2.VideoCapture(str(root / "directed" / "preview.mp4"))
    colors = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        colors.append(int(frame.mean(axis=(0, 1)).argmax()))
    capture.release()
    assert colors == [0] * 30 + [2] * 30


def test_identical_context_reuses_raw_model_response(library):
    root, db, audio = seed(library)
    provider = Provider()
    dispatches = []
    for i in range(2):
        output = root / f"cached-{i}"
        assert (
            generate_library_cut(
                db, audio, output, queries=["red", "blue"], duration=2, fusion_provider=provider
            )["status"]
            == "planned"
        )
        dispatches.append(json.loads((output / "report.json").read_text())["model_dispatches"])
    assert provider.calls == 1 and dispatches == [1, 0]


def test_saved_response_is_bound_to_exact_context(library):
    root, db, audio = seed(library)
    generate_library_cut(
        db, audio, root / "prepared", queries=["red", "blue"], duration=2, prepare_fusion=True
    )
    context = json.loads((root / "prepared" / "context.json").read_text())
    raw = dict(
        context_id=context["context_id"],
        status="ready",
        summary="Saved response",
        clips=[
            dict(
                shot_id=c["shot_id"], duration_seconds=1, purpose="Show subject", transition_reason="Continue"
            )
            for c in context["candidates"]
        ],
    )
    response = root / "response.json"
    response.write_text(json.dumps(raw))
    assert (
        generate_library_cut(
            db, audio, root / "saved", queries=["red", "blue"], duration=2, fusion_response=response
        )["status"]
        == "planned"
    )
    assert (
        generate_library_cut(
            db,
            audio,
            root / "stale",
            queries=["red", "blue"],
            duration=2,
            fusion_response=response,
            brief="Different intent",
        )["status"]
        == "error"
    )
    assert not (root / "stale" / "plan.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["clips"][0].update(shot_id="invented"),
        lambda r: r["clips"].__setitem__(1, copy.deepcopy(r["clips"][0])),
        lambda r: r["clips"].pop(),
        lambda r: r["clips"][0].update(duration_seconds=float("nan")),
        lambda r: r["clips"][0].update(duration_seconds=1.5),
        lambda r: r.update(context_id="0" * 64),
        lambda r: r.update(status="insufficient_context"),
    ],
)
def test_invalid_proposals_never_publish_a_plan(library, change):
    root, db, audio = seed(library)
    assert (
        generate_library_cut(
            db, audio, root / "invalid", queries=["red", "blue"], duration=2, fusion_provider=Provider(change)
        )["status"]
        == "error"
    )
    assert not (root / "invalid" / "plan.json").exists()
    assert not (root / "invalid" / "preview.mp4").exists()
    report = json.loads((root / "invalid" / "report.json").read_text())
    assert report["model_dispatches"] == 1


def test_known_source_capacity_shortage_stops_before_dispatch(library):
    root, db, audio, add = library
    add("only.mp4", (0, 0, 240), ["person"])

    class Forbidden:
        def generate(self, request):
            raise AssertionError("Capacity shortage must not be billed")

    assert (
        generate_library_cut(
            db, audio, root / "short", queries=["person"], duration=2, fusion_provider=Forbidden()
        )["status"]
        == "insufficient_capacity"
    )
    assert json.loads((root / "short" / "report.json").read_text())["model_dispatches"] == 0


def test_model_refusal_is_explicit_and_not_replaced_with_local_edit(library):
    root, db, audio = seed(library)

    def refuse(r):
        r.update(status="insufficient_context", clips=[], summary="Evidence cannot support the brief")

    result = generate_library_cut(
        db, audio, root / "refused", queries=["red", "blue"], duration=2, fusion_provider=Provider(refuse)
    )
    assert result["status"] == "insufficient_context"
    assert not (root / "refused" / "plan.json").exists()


def test_failed_dispatch_is_recorded(library):
    root, db, audio = seed(library)

    class Broken:
        name, model = "fake", "broken"

        def generate(self, request):
            raise RuntimeError("unavailable")

    assert (
        generate_library_cut(
            db, audio, root / "failed", queries=["red", "blue"], duration=2, fusion_provider=Broken()
        )["status"]
        == "error"
    )
    assert json.loads((root / "failed" / "report.json").read_text())["model_dispatches"] == 1


def test_cli_prepare_never_constructs_a_provider(library, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline operation attempted inference")

    monkeypatch.setattr("http.client.HTTPConnection.connect", forbidden)
    monkeypatch.setattr("http.client.HTTPSConnection.connect", forbidden)
    from clipflow.interfaces.cli import main

    root, db, audio = seed(library)

    assert (
        main(
            [
                "generate-library",
                "--catalog",
                str(db),
                "--audio",
                str(audio),
                "--output-dir",
                str(root / "cli-prepare"),
                "--query",
                "red",
                "--query",
                "blue",
                "--duration",
                "2",
                "--prepare-fusion",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "prepared"


def test_source_mutation_during_global_planning_prevents_publication(library):
    root, db, audio = seed(library)

    def mutate(response):
        with (root / "red.mp4").open("ab") as handle:
            handle.write(b"changed during planning")

    result = generate_library_cut(
        db, audio, root / "changed", queries=["red", "blue"], duration=2, fusion_provider=Provider(mutate)
    )
    assert result["status"] == "error"
    assert not (root / "changed" / "plan.json").exists()
    assert "content changed" in json.loads((root / "changed" / "report.json").read_text())["error"]


def test_model_wait_does_not_hold_a_catalog_read_transaction(library):
    import sqlite3

    root, db, audio = seed(library)

    def write_catalog(response):
        with sqlite3.connect(db, timeout=0.1) as connection:
            connection.execute("UPDATE sources SET path=path")

    result = generate_library_cut(
        db,
        audio,
        root / "unlocked",
        queries=["red", "blue"],
        duration=2,
        fusion_provider=Provider(write_catalog),
    )
    assert result["status"] == "planned"
