"""Bounded description jobs retain completed work across failure and interruption."""

import json

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION


class Provider:
    name = "test"
    model = "one"

    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def generate(self, request):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("provider unavailable")
        return json.dumps({"descriptions": [dict(scene_id=c.candidate_index,
            subject="A person <script>", action="Stands", final_visible_state="Standing",
            action_completion="uncertain", uncertainty="Identity unknown") for c in request.scene_cards]})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from clipflow.application.sources import descriptions as module

    source, database = tmp_path / "source.mp4", tmp_path / "catalog.sqlite3"
    source.write_bytes(b"source")
    candidates = [CandidateSegment(asset_id="s", file_path=str(source), source_start=i * 2,
                                  source_end=i * 2 + 2) for i in range(4)]
    with SourceCatalog(database) as catalog:
        catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)

    def cards(rows, max_frames=12):
        return ([SceneCard(i, f"image-{c.source_start}".encode(), "image/jpeg") for i, c in enumerate(rows)],
                [[c.source_start + .1, c.source_end - .1] for c in rows])

    monkeypatch.setattr(module, "create_description_cards", cards)
    return module, source, database


def test_prepare_only_and_resume_do_not_call_provider(setup):
    module, source, database = setup
    provider = Provider()
    prepared = module.describe_source(source, database, provider, limit=4, batch_size=2, prepare_only=True)
    assert provider.calls == 0 and prepared["pending"] == 4
    done = module.describe_source(source, database, provider, limit=4, batch_size=2)
    assert provider.calls == 2 and done["ready"] == 4
    again = module.describe_source(source, database, provider, limit=4, batch_size=2)
    assert provider.calls == 2 and again["ready"] == 4
    html = done["review"].read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "<script>" not in html


def test_failure_keeps_earlier_batches_and_retries_only_missing(setup):
    module, source, database = setup
    provider = Provider(fail_on=2)
    with pytest.raises(RuntimeError, match="unavailable"):
        module.describe_source(source, database, provider, limit=4, batch_size=2)
    with SourceCatalog(database) as catalog:
        assert catalog.connection.execute("SELECT status,count(*) FROM shot_descriptions GROUP BY status").fetchall() == [
            ("failed", 2), ("ready", 2)]
    done = module.describe_source(source, database, provider, limit=4, batch_size=2)
    assert provider.calls == 3 and done["ready"] == 4


def test_malformed_response_is_saved_and_failed_batch_can_retry(setup):
    module, source, database = setup

    class MalformedProvider(Provider):
        def generate(self, request):
            if self.calls == 0:
                self.calls += 1
                return '{"descriptions": []}'
            return super().generate(request)

    provider = MalformedProvider()
    with pytest.raises(ValueError):
        module.describe_source(source, database, provider, limit=2)
    with SourceCatalog(database) as catalog:
        rows = catalog.connection.execute(
            "SELECT status,raw_response,description_json FROM shot_descriptions"
        ).fetchall()
        assert rows == [("failed", '{"descriptions": []}', None)] * 2
    done = module.describe_source(source, database, provider, limit=2)
    assert done["ready"] == 2 and provider.calls == 2


def test_saved_raw_recovers_after_partial_publication_without_rebilling(setup, monkeypatch):
    module, source, database = setup
    provider = Provider()
    original = SourceCatalog.finish_description
    published = []

    def interrupt(self, *args, **kwargs):
        if published:
            raise KeyboardInterrupt("interrupted publication")
        published.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SourceCatalog, "finish_description", interrupt)
    with pytest.raises(KeyboardInterrupt):
        module.describe_source(source, database, provider, limit=2, batch_size=2)
    monkeypatch.setattr(SourceCatalog, "finish_description", original)
    done = module.describe_source(source, database, provider, limit=2, batch_size=1)
    assert done["ready"] == 2 and provider.calls == 1


def test_model_change_creates_new_recipe_without_deleting_old_descriptions(setup):
    module, source, database = setup
    provider = Provider()
    module.describe_source(source, database, provider, limit=2)
    provider.model = "two"
    done = module.describe_source(source, database, provider, limit=2)
    assert provider.calls == 2 and done["ready"] == 2
    with SourceCatalog(database) as catalog:
        assert catalog.connection.execute("SELECT count(*) FROM description_recipes").fetchone()[0] == 2
        assert catalog.connection.execute("SELECT count(*) FROM shot_descriptions WHERE status='ready'").fetchone()[0] == 4


def test_concurrent_description_jobs_are_rejected(setup):
    from clipflow.catalog.cache import description_lock

    module, source, database = setup
    with description_lock(database):
        with pytest.raises(RuntimeError, match="already"):
            module.describe_source(source, database, Provider(), prepare_only=True)


def test_missing_index_does_not_trigger_expensive_source_analysis(tmp_path):
    from clipflow.application.sources.descriptions import describe_source

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    with pytest.raises(ValueError, match="index-source"):
        describe_source(source, tmp_path / "catalog.sqlite3", Provider())


def test_review_path_cannot_overwrite_source_or_database(setup):
    module, source, database = setup
    for destination in (source, database):
        before = destination.read_bytes()
        provider = Provider()
        with pytest.raises(ValueError, match="review"):
            module.describe_source(source, database, provider, review_path=destination)
        assert destination.read_bytes() == before and provider.calls == 0


@pytest.mark.parametrize("bad_times", [None, [-1], [1.9, .1], [float('nan')]])
def test_malformed_card_batch_cannot_be_registered_or_dispatched(setup, monkeypatch, bad_times):
    module, source, database = setup
    provider = Provider()

    def broken(rows, max_frames=12):
        cards = [SceneCard(i, b"image", "image/jpeg") for i, _ in enumerate(rows)]
        if bad_times is None:
            return cards[:-1], [[.1, 1.8] for _ in rows]
        return cards, [bad_times for _ in rows]

    monkeypatch.setattr(module, "create_description_cards", broken)
    with pytest.raises(ValueError):
        module.describe_source(source, database, provider, limit=2, prepare_only=True)
    assert provider.calls == 0
    with SourceCatalog(database) as catalog:
        assert catalog.connection.execute("SELECT count(*) FROM shot_descriptions").fetchone()[0] == 0


def test_source_mutation_during_sampling_stops_before_dispatch(setup, monkeypatch):
    module, source, database = setup
    original = module.create_description_cards

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        source.write_bytes(b"changed source")
        return result

    provider = Provider()
    monkeypatch.setattr(module, "create_description_cards", changed)
    with pytest.raises(ValueError, match="changed"):
        module.describe_source(source, database, provider, limit=2)
    assert provider.calls == 0


def test_corrupt_asset_is_restored_without_rebilling_ready_description(setup):
    module, source, database = setup
    provider = Provider()
    module.describe_source(source, database, provider, limit=2)
    image = next((database.parent / "assets").glob("*.jpg"))
    image.write_bytes(b"corrupted")
    done = module.describe_source(source, database, provider, limit=2)
    assert done["ready"] == 2 and provider.calls == 1
    assert image.read_bytes() != b"corrupted"


def test_bad_persisted_sampling_metadata_is_restored_from_source(setup):
    module, source, database = setup
    provider = Provider()
    module.describe_source(source, database, provider, limit=2)
    with SourceCatalog(database) as catalog:
        rows = catalog.connection.execute("SELECT rowid,evidence_json FROM shot_descriptions").fetchall()
        for row_id, payload in rows:
            changed = {**json.loads(payload), "sample_times": [-1]}
            with catalog.connection:
                catalog.connection.execute("UPDATE shot_descriptions SET evidence_json=? WHERE rowid=?",
                                           (json.dumps(changed), row_id))
    module.describe_source(source, database, provider, limit=2)
    with SourceCatalog(database) as catalog:
        for (payload,) in catalog.connection.execute("SELECT evidence_json FROM shot_descriptions"):
            assert min(json.loads(payload)["sample_times"]) >= 0
    assert provider.calls == 1



def test_automatic_fill_reuses_ready_observations_from_other_models(setup):
    module, source, database = setup
    first = Provider()
    module.describe_source(source, database, first, limit=2)
    second = Provider()
    second.model = 'different-model'
    filled = module.describe_source(source, database, second, limit=4, reuse_ready=True)
    assert filled['selected'] == 2 and filled['ready'] == 2 and second.calls == 1
    with SourceCatalog(database) as catalog:
        rows = catalog.connection.execute('SELECT count(*) FROM shot_descriptions').fetchone()[0]
    assert rows == 4



def test_automatic_fill_repairs_corrupt_ready_evidence_locally(setup):
    module, source, database = setup
    provider = Provider()
    module.describe_source(source, database, provider, limit=4)
    images = list((database.parent / 'assets').glob('*.jpg'))
    assert images
    images[0].write_bytes(b'corrupt image')
    recovered = module.describe_source(source, database, provider, limit=4, reuse_ready=True)
    assert recovered['selected'] == 1 and recovered['ready'] == 1
    assert provider.calls == 1
    assert images[0].read_bytes() != b'corrupt image'


def test_threads_of_one_song_share_the_catalog_lock_but_other_holders_are_rejected(tmp_path):
    # Replay of 33c6c1bb with two chapters at once: the second chapter hit its own job's lock.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from clipflow.catalog.cache import description_lock, shared_catalog_locks
    from clipflow.tracing import submit_with_trace

    database = tmp_path / "catalog.sqlite3"
    both_inside = threading.Barrier(2, timeout=5)

    def chapter():
        with description_lock(database):
            both_inside.wait()

    with shared_catalog_locks(), ThreadPoolExecutor(2) as pool:
        for future in [submit_with_trace(pool, chapter) for _ in range(2)]:
            future.result()
        with description_lock(database):
            # Outside the shared scope another holder is still rejected while the song holds it.
            def outsider():
                with description_lock(database):
                    pass
            with pytest.raises(RuntimeError, match="already"):
                ThreadPoolExecutor(1).submit(outsider).result()
    with description_lock(database):
        pass  # released once the last sharer left
