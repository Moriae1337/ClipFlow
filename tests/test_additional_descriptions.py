"""Additional description jobs freeze a quota instead of redrawing a total sample."""

import json

import pytest
from tests.test_source_descriptions import Provider

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.interfaces.commands import providers as command_providers
from clipflow.interfaces.commands import sources as source_commands


@pytest.fixture
def library(tmp_path, monkeypatch):
    from clipflow.application.sources import descriptions as module

    source, database, job = tmp_path / "source.mp4", tmp_path / "catalog.sqlite3", tmp_path / "add15.json"
    source.write_bytes(b"source")
    candidates = [CandidateSegment(asset_id="s", file_path=str(source), source_start=i * 2,
                                  source_end=i * 2 + 2) for i in range(20)]
    with SourceCatalog(database) as catalog:
        catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
    monkeypatch.setattr(module, "create_description_cards", lambda rows, max_frames=12: (
        [SceneCard(i, f"image-{c.source_start}".encode(), "image/jpeg") for i,c in enumerate(rows)],
        [[c.source_start+.1, c.source_end-.1] for c in rows]))
    provider = Provider()
    module.describe_source(source, database, provider, limit=5)
    return module, source, database, job, provider


def run(library, **kwargs):
    module, source, database, job, provider = library
    return module.describe_source(source, database, provider, additional=15, job_path=job, **kwargs)


def test_adds_fifteen_not_another_total_limit_and_repeat_is_free(library):
    done = run(library)
    assert done["selected"] == 15 and done["ready"] == 15
    assert done["catalog_ready"] == 20 and done["already_ready"] == 5
    assert done["model_dispatches"] == 3 and library[-1].calls == 4
    before = library[3].read_bytes()
    again = run(library, batch_size=2)
    assert again["model_dispatches"] == 0 and again["catalog_ready"] == 20
    assert library[3].read_bytes() == before and library[-1].calls == 4


def test_prepare_only_freezes_ids_and_reports_budget(library):
    before = library[-1].calls
    prepared = run(library, prepare_only=True)
    manifest = json.loads(library[3].read_text())
    assert len(manifest["selected_shot_ids"]) == 15
    assert len(manifest["baseline_ready_ids"]) == 5
    assert not set(manifest["selected_shot_ids"]) & set(manifest["baseline_ready_ids"])
    assert prepared["planned_batches"] == 3 and prepared["pending"] == 15
    assert library[-1].calls == before and prepared["model_dispatches"] == 0


def test_failed_batch_resumes_same_job_without_extra_scenes(library):
    library[-1].fail_on = 3
    with pytest.raises(RuntimeError, match="unavailable"):
        run(library)
    before = library[3].read_bytes()
    done = run(library)
    assert done["model_dispatches"] == 2 and done["catalog_ready"] == 20
    assert library[3].read_bytes() == before


def test_interruption_and_new_batch_size_keep_same_selection(library):
    provider = library[-1]
    original = provider.generate

    def interrupt(request):
        if provider.calls == 2:
            raise KeyboardInterrupt("cancelled")
        return original(request)

    provider.generate = interrupt
    with pytest.raises(KeyboardInterrupt):
        run(library)
    before = library[3].read_bytes()
    provider.generate = original
    done = run(library, batch_size=2)
    assert done["catalog_ready"] == 20 and done["model_dispatches"] == 5
    assert library[3].read_bytes() == before


def test_saved_raw_is_counted_as_local_recovery_not_a_planned_paid_batch(library, monkeypatch):
    original = SourceCatalog.finish_description
    published = []

    def interrupt(self, *args, **kwargs):
        if published:
            raise KeyboardInterrupt("interrupted publication")
        published.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SourceCatalog, "finish_description", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(library)
    monkeypatch.setattr(SourceCatalog, "finish_description", original)
    prepared = run(library, prepare_only=True)
    assert prepared["planned_batches"] == 2 and prepared["locally_recoverable"] == 4
    assert prepared["model_dispatches"] == 0
    resumed = run(library)
    assert resumed["catalog_ready"] == 20 and resumed["model_dispatches"] == 2
    assert library[-1].calls == 4


@pytest.mark.parametrize("change", ["model", "quota", "unknown_id"])
def test_changed_job_scope_is_rejected_before_dispatch(library, change):
    run(library, prepare_only=True)
    module, source, database, job, provider = library
    before = provider.calls
    quota = 15
    if change == "model":
        provider.model = "other"
    elif change == "quota":
        quota = 14
    else:
        payload = json.loads(job.read_text())
        payload["selected_shot_ids"][0] = "unknown"
        job.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="job"):
        module.describe_source(source, database, provider, additional=quota, job_path=job)
    assert provider.calls == before


def test_new_job_when_library_complete_selects_nothing(library):
    run(library)
    module, source, database, job, provider = library
    result = module.describe_source(source, database, provider, additional=15,
                                    job_path=job.with_name("next.json"))
    assert result["selected"] == 0 and result["planned_batches"] == 0
    assert result["model_dispatches"] == 0 and result["catalog_ready"] == 20


def test_additional_requires_explicit_job_before_any_request(library):
    module, source, database, _, provider = library
    before = provider.calls
    with pytest.raises(ValueError, match="job"):
        module.describe_source(source, database, provider, additional=15)
    assert provider.calls == before


def test_cli_additional_and_limit_are_mutually_exclusive():
    from clipflow.interfaces.parser import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(["describe-source", "--video", "source.mp4", "--limit", "5",
                                   "--additional", "15", "--job", "add.json"])


def test_cli_passes_additional_job_to_application(tmp_path, monkeypatch, capsys):
    from clipflow.interfaces import cli
    provider = Provider()
    seen = []
    monkeypatch.setattr(command_providers, "create_director_provider", lambda *a, **k: provider)
    monkeypatch.setattr(source_commands, "describe_source", lambda *a, **k: seen.append(k) or
                        {"review": tmp_path / "review.html", "planned_batches": 3})
    assert cli.main(["describe-source", "--video", "s.mp4", "--additional", "15",
                     "--job", str(tmp_path / "add.json"), "--prepare-only"]) == 0
    assert seen[0]["additional"] == 15 and seen[0]["job_path"] == tmp_path / "add.json"
    assert json.loads(capsys.readouterr().out)["planned_batches"] == 3


def test_uniform_sample_prefers_usable_shot_lengths_and_falls_back(tmp_path, monkeypatch):
    import sqlite3

    from clipflow.application.sources import descriptions as module

    source, database = tmp_path / "mixed.mp4", tmp_path / "catalog.sqlite3"
    source.write_bytes(b"mixed source")
    # Alternate 0.5 s flashes with 2 s shots: only the long ones can hold 0.8 s on screen.
    lengths = [0.5 if i % 2 else 2.0 for i in range(12)]
    starts = [sum(lengths[:i]) for i in range(12)]
    candidates = [
        CandidateSegment(asset_id="m", file_path=str(source), source_start=a, source_end=a + n)
        for a, n in zip(starts, lengths)
    ]
    with SourceCatalog(database) as catalog:
        catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)
    monkeypatch.setattr(module, "create_description_cards", lambda rows, max_frames=12: (
        [SceneCard(i, f"image-{c.source_start}".encode(), "image/jpeg") for i, c in enumerate(rows)],
        [[c.source_start + .1, c.source_end - .1] for c in rows]))

    def described():
        with sqlite3.connect(database) as connection:
            rows = connection.execute("""SELECT s.source_end - s.source_start FROM shot_descriptions d
                JOIN shots s ON s.shot_id = d.shot_id WHERE d.status = 'ready'""").fetchall()
        return sorted(round(r[0], 2) for r in rows)

    module.describe_source(source, database, Provider(), limit=4, min_shot_seconds=0.83)
    assert described() == [2.0] * 4

    # Asking for more than the six usable shots keeps the old uniform sample over all shots.
    module.describe_source(source, database, Provider(), limit=8, min_shot_seconds=0.83, reuse_ready=True)
    assert 0.5 in described()

    with pytest.raises(ValueError, match="Minimum shot length"):
        module.describe_source(source, database, Provider(), limit=4, min_shot_seconds=-1)


def test_description_sample_scales_with_target_and_hold_matches_the_shortest_cut():
    from clipflow.application.generate import MIN_HOLD_SECONDS, description_sample_size
    from clipflow.planning.sequence_timing import CUT_MIN_HOLD_SECONDS

    assert [description_sample_size(d) for d in (5, 30, 45, 127.64, 300)] == [30, 90, 135, 383, 400]
    # Live dc2b4b95: a 0.8 s floor hid 0.5-0.8 s fight shots that timing could already cut.
    assert MIN_HOLD_SECONDS == CUT_MIN_HOLD_SECONDS


def test_a_short_fight_shot_longer_than_the_shortest_cut_joins_the_chapter_scope():
    from clipflow.application.editing.block_selection import block_shot_ids
    from clipflow.application.generate import MIN_HOLD_SECONDS

    ids = dict(source_id="s", analysis_id="a")
    snapshot = dict(ids, shots=[dict(shot_id=sid, candidate=dict(source_start=a, source_end=b))
                                for sid, a, b in (("long", 0, 2), ("fight", 2, 2.6), ("flash", 2.6, 2.9))])
    assert block_shot_ids(snapshot, dict(ids, block_seconds=30), [0], MIN_HOLD_SECONDS + 1 / 30) == ["long", "fight"]
