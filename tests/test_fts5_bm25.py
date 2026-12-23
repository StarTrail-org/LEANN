import json
import sqlite3
import unicodedata
from unittest.mock import Mock

import numpy as np
import pytest
from leann.api import BACKEND_REGISTRY, Fts5BM25Index, LeannBuilder, LeannSearcher


def test_fts5_bm25_matches_chinese_substrings_after_reopen(tmp_path):
    db_path = tmp_path / "passages.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit(
        [
            {"id": "database", "text": "数据库检索系统"},
            {"id": "image", "text": "图像分类系统"},
        ]
    )
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        assert [result.id for result in reopened.search("数据库")] == ["database"]
    finally:
        reopened.close()


def test_fts5_bm25_matches_decomposed_accents_after_reopen(tmp_path):
    db_path = tmp_path / "accents.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit([{"id": "word", "text": "caféine"}, {"id": "prefix", "text": "cafe"}])
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        for query in ("caféine", "cafe\u0301ine"):
            assert [result.id for result in reopened.search(query)] == ["word"]
    finally:
        reopened.close()


@pytest.mark.parametrize("term", ["데이터", "データ"])
def test_fts5_bm25_indexes_decomposed_cjk_on_fit_and_update(tmp_path, term):
    db_path = tmp_path / "passages.sqlite"
    decomposed = unicodedata.normalize("NFD", term)
    index = Fts5BM25Index(str(db_path))
    index.fit([{"id": "initial", "text": decomposed}])
    try:
        index.update([], [{"id": "added", "text": decomposed}])
    finally:
        index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        for query in (term, decomposed):
            assert {hit.id for hit in reopened.search(query)} == {"initial", "added"}
    finally:
        reopened.close()


def test_fts5_bm25_keeps_legacy_database_query_format(tmp_path):
    db_path = tmp_path / "legacy.sqlite"
    index = Fts5BM25Index(str(db_path), cjk_ngrams=False)
    index.fit([{"id": "database", "text": "database retrieval"}])
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        assert [result.id for result in reopened.search("database")] == ["database"]
    finally:
        reopened.close()


@pytest.mark.parametrize("cjk_text", ["数据库", "データベース", "데이터베이스"])
@pytest.mark.parametrize("query", ["Python", "SQL"])
def test_fts5_bm25_preserves_words_adjacent_to_cjk(tmp_path, cjk_text, query):
    db_path = tmp_path / "mixed.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit(
        [
            {"id": "mixed", "text": f"Python{cjk_text}SQL"},
            {"id": "unrelated", "text": "unrelated document"},
        ]
    )
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        assert [result.id for result in reopened.search(query)] == ["mixed"]
    finally:
        reopened.close()


@pytest.mark.parametrize("query", ["Python数据库", "数据库Python", "Python数据库SQL", "2026数据库"])
def test_fts5_bm25_splits_mixed_script_query_terms(tmp_path, query):
    db_path = tmp_path / "queries.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit(
        [
            {"id": "database", "text": "数据库检索系统"},
            {"id": "partial", "text": "数据分析"},
            {"id": "unrelated", "text": "image classification"},
        ]
    )
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        # Match the CJK term independently of the Latin/number terms, while
        # still requiring all its bigrams (the partial match must be excluded).
        assert [result.id for result in reopened.search(query)] == ["database"]
    finally:
        reopened.close()


def test_fts5_bm25_search_is_safe_across_threads(tmp_path):
    """Concurrent search() calls share one sqlite connection; it must be
    created with check_same_thread=False or multi-threaded servers crash
    with ProgrammingError on the second thread."""
    import threading

    db_path = tmp_path / "threads.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit([{"id": "doc", "text": "concurrent retrieval test"}])

    errors = []

    def worker():
        try:
            for _ in range(20):
                index.search("concurrent")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    index.close()

    assert not errors, f"cross-thread search raised: {errors[:1]}"


def test_searcher_cleanup_closes_bm25_connection(tmp_path, monkeypatch):
    monkeypatch.setitem(BACKEND_REGISTRY, "bm25-test", Mock())
    path = str(tmp_path / "docs.leann")
    builder = LeannBuilder(backend_name="bm25-test", dimensions=2)
    builder.add_text("coral reefs")
    builder.build_index_from_arrays(path, ["reef"], np.zeros((1, 2), dtype=np.float32))

    with LeannSearcher(path, enable_warmup=False, recompute_embeddings=False) as searcher:
        hits = searcher.search("coral", top_k=1, vector_weight=0.0)
        assert [hit.id for hit in hits] == ["reef"]
        assert isinstance(searcher.bm25_scorer, Fts5BM25Index)
        connection = searcher.bm25_scorer._conn
        assert connection is not None

    # Keep a reference so that dropping the scorer without closing it cannot pass.
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    searcher.cleanup()


def test_build_from_arrays_writes_bm25_index(tmp_path, monkeypatch):
    monkeypatch.setitem(BACKEND_REGISTRY, "bm25-test", Mock())
    path = str(tmp_path / "docs.leann")
    builder = LeannBuilder(backend_name="bm25-test", dimensions=2)
    builder.add_text("coral reefs")
    builder.build_index_from_arrays(path, ["reef"], np.zeros((1, 2), dtype=np.float32))

    meta = json.loads((tmp_path / "docs.leann.meta.json").read_text(encoding="utf-8"))
    assert meta["bm25_backend"] == "fts5"
    index = Fts5BM25Index(str(tmp_path / meta["bm25_db"]))
    assert [hit.id for hit in index.search("coral")] == ["reef"]
    index.close()
