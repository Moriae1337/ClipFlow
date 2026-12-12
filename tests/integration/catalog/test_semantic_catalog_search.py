"""Local semantic retrieval preserves evidence scope and reusable vector identity."""

import json

import pytest
from tests.integration.catalog.test_catalog_search import caption, library as library

from clipflow.interfaces.commands import search as search_commands


class Encoder:
    dimension = 3

    def __init__(self):
        self.identity = {"model":"fake","revision":"one","dimension":3}
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[1.,0.,0.] if 'goggles' in text.lower() or text == 'portrait'
                else [0.,0.,1.] if text == 'spaceship' else [0.,1.,0.] for text in texts]


def search(library, query, encoder, **kwargs):
    from clipflow.catalog.search import semantic_search
    return semantic_search(library[0].connection,library[1]["analysis_id"],query,encoder,**kwargs)


def test_semantic_recovers_without_shared_word_and_reuses_all_embeddings(library):
    encoder = Encoder()
    hits = search(library,"portrait",encoder)
    assert hits[0]["description_key"] == library[5]
    assert hits[0]["semantic_similarity"] == 1 and hits[0]["retrieval"] == "semantic"
    count = len(encoder.calls)
    assert search(library,"portrait",encoder) == hits and len(encoder.calls) == count
    assert not search(library,"spaceship",encoder)


def test_model_and_description_changes_invalidate_vectors(library):
    encoder = Encoder()
    search(library,"portrait",encoder)
    before = sum(map(len,encoder.calls))
    encoder.identity = {**encoder.identity,"revision":"two"}
    search(library,"portrait",encoder)
    assert sum(map(len,encoder.calls)) == before*2
    before = sum(map(len,encoder.calls))
    library[2](0,caption(subject="Another person",action="Sleeps",final="Eyes closed"),recipe="new")
    assert not search(library,"portrait",encoder)
    assert sum(map(len,encoder.calls)) == before+1


@pytest.mark.parametrize("vector", [[0,0,0],[float('nan'),0,1],[1,0],[float('inf'),0,1]])
def test_invalid_encoder_output_is_not_cached(library,vector):
    encoder = Encoder()
    encoder.encode = lambda texts: [vector for _ in texts]
    with pytest.raises(ValueError): search(library,"portrait",encoder)
    assert library[0].connection.execute('SELECT count(*) FROM text_embeddings').fetchone()[0] == 0


def test_corrupt_cache_is_recomputed_from_local_encoder(library):
    encoder = Encoder()
    search(library,"portrait",encoder)
    before = len(encoder.calls)
    with library[0].connection:
        library[0].connection.execute("UPDATE text_embeddings SET vector_json='[0,0,0]'")
    hits = search(library,"portrait",encoder)
    assert hits and len(encoder.calls)>before


def test_semantic_uses_latest_recipe_and_raw_duration_scope(library):
    encoder = Encoder()
    assert not search(library,"portrait",encoder,min_duration=3)
    library[2](0,caption(action="Sleeps",final="Eyes closed"),recipe="new")
    assert not search(library,"portrait",encoder)
    assert search(library,"portrait",encoder,recipe_id=library[5][1])


def test_hybrid_keeps_deduplicated_provenance(library):
    from clipflow.catalog.search import hybrid_search
    hits = hybrid_search(library[0].connection,library[1]["analysis_id"],"goggles",Encoder())
    assert len(hits) == 1 and hits[0]["retrieval"] == "hybrid"
    assert hits[0]["lexical_rank"] is not None and hits[0]["semantic_similarity"] == 1
    assert hits[0]["fusion_score"] > 0


def test_search_application_accepts_injected_local_encoder(library,tmp_path):
    from clipflow.application.sources.search import search_source
    output=tmp_path/'semantic.json'
    result=search_source(library[3],library[4],["portrait"],output_path=output,
                         search_mode="hybrid",encoder=Encoder())
    report=json.loads(output.read_text())
    assert result['selected']==1 and report['search_mode']=='hybrid'
    assert report['embedding_model']['model']=='fake'
    assert 'semantic' in result['review'].read_text()


def test_lexical_default_does_not_construct_encoder(library,tmp_path,monkeypatch):
    from clipflow.application.sources import search as module
    def forbidden(): raise AssertionError('Lexical search must not load a local model')
    monkeypatch.setattr(module,'LocalTextEncoder',forbidden)
    module.search_source(library[3],library[4],["goggles"],output_path=tmp_path/'lexical.json')


def test_cli_passes_hybrid_mode_without_api_provider(tmp_path,monkeypatch,capsys):
    from clipflow.interfaces import cli
    seen=[]
    monkeypatch.setattr(search_commands, 'search_source',lambda *a,**k:seen.append(k) or
        {'output':tmp_path/'o.json','review':tmp_path/'o.html'})
    assert cli.main(['search-source','--video','v.mp4','--query','portrait','--search-mode','hybrid',
                     '--min-similarity','.4','--output',str(tmp_path/'o.json')])==0
    assert seen[0]['search_mode']=='hybrid' and seen[0]['min_similarity']==.4


def test_concurrent_chapters_load_the_local_model_once(monkeypatch):
    # Replay of 33c6c1bb with two chapters at once: simultaneous loads broke Torch's meta tensors.
    import sys
    import threading
    import time
    import types
    from clipflow.catalog import encoder

    built = []

    class Model:
        def __init__(self, *args, **kwargs):
            built.append(args)
            time.sleep(0.05)  # widen the window two unguarded loads would share
        def encode(self, texts, **kwargs):
            return [[0.0]] * len(texts)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Model))
    monkeypatch.setattr(encoder, "_LOADED", {})
    monkeypatch.setattr(encoder, "version", lambda name: "0")
    threads = [threading.Thread(target=lambda: encoder.LocalTextEncoder().encode(["x"])) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(built) == 1
