"""Vector-cache writes preserve standalone and caller-owned transaction boundaries."""

import sqlite3
from contextlib import closing

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.catalog.search import cached_embeddings

pytestmark = pytest.mark.core


class Encoder:
    identity = {"model": "transaction-test", "dimension": 2}
    dimension = 2

    def encode(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_standalone_vector_cache_is_committed(tmp_path):
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        cached_embeddings(catalog.connection, Encoder(), ["first", "second"])
        assert not catalog.connection.in_transaction
        with closing(sqlite3.connect(path)) as reader:
            assert reader.execute("SELECT count(*) FROM text_embeddings").fetchone() == (2,)
            assert reader.execute("SELECT count(*) FROM embedding_models").fetchone() == (1,)


def test_vector_cache_does_not_commit_callers_transaction(tmp_path):
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        connection = catalog.connection
        connection.execute("INSERT INTO sources VALUES ('pending', 'video.mp4')")
        cached_embeddings(connection, Encoder(), ["first"])
        assert connection.in_transaction
        connection.rollback()
        for table in ("sources", "text_embeddings", "embedding_models"):
            assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


@pytest.mark.parametrize("outer_transaction", [False, True])
def test_failed_vector_batch_rolls_back_only_its_own_writes(tmp_path, outer_transaction):
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        connection = catalog.connection
        connection.execute(
            "CREATE TRIGGER reject_second_vector BEFORE INSERT ON text_embeddings "
            "WHEN (SELECT count(*) FROM text_embeddings) = 1 "
            "BEGIN SELECT RAISE(ABORT, 'second vector rejected'); END"
        )
        if outer_transaction:
            connection.execute("INSERT INTO sources VALUES ('pending', 'video.mp4')")
        with pytest.raises(sqlite3.IntegrityError, match="second vector rejected"):
            cached_embeddings(connection, Encoder(), ["first", "second"])
        assert connection.in_transaction == outer_transaction
        assert connection.execute("SELECT count(*) FROM sources").fetchone() == (int(outer_transaction),)
        assert connection.execute("SELECT count(*) FROM text_embeddings").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM embedding_models").fetchone() == (0,)
        connection.rollback()
