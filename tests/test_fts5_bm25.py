import json
import sqlite3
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


def _search_new_index(tmp_path, texts, query):
    """Index texts under their positions, reopen the database and return the matching ones."""
    db_path = tmp_path / "passages.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit([{"id": str(i), "text": text} for i, text in enumerate(texts)])
    index.close()

    reopened = Fts5BM25Index(str(db_path))
    try:
        return [texts[int(result.id)] for result in reopened.search(query)]
    finally:
        reopened.close()


@pytest.mark.parametrize(
    ("query", "text", "other"),
    [
        ("किताब", "यह किताब नई है", "कल रात बारिश हुई"),  # Hindi
        ("புத்தகம்", "இது ஒரு புத்தகம்", "பூனை தூங்குகிறது"),  # Tamil
        ("বাংলাদেশ", "আমি বাংলাদেশ থেকে এসেছি", "লাল দরজা বন্ধ"),  # Bengali
        ("শ্রী", "শ্\u200dরী এখানে", "রীতি শেষ"),  # zero-width joiner inside a word
    ],
)
def test_fts5_bm25_keeps_words_with_vowel_signs_whole(tmp_path, query, text, other):
    assert _search_new_index(tmp_path, [text, other], query) == [text]


@pytest.mark.parametrize(
    ("plain", "marked"),
    [
        ("المدرسة", "المَدْرَسَةِ"),
        ("المدرسة", "المـــدرسة"),
        ("هذا", "هٰذا"),
        ("שלום", "שָׁלוֹם"),
    ],
)
def test_fts5_bm25_ignores_arabic_and_hebrew_vowel_marks(tmp_path, plain, marked):
    texts = [plain, marked]
    assert sorted(_search_new_index(tmp_path, texts, plain)) == sorted(texts)
    assert sorted(_search_new_index(tmp_path, texts, marked)) == sorted(texts)


@pytest.mark.parametrize(
    ("query", "text", "other"),
    [
        ("ตลาด", "ฉันไปตลาดน้ำทุกวัน", "แมวนอนหลับ"),  # Thai
        ("ຕະຫຼາດ", "ຂ້ອຍໄປຕະຫຼາດທຸກມື້", "ແມວນອນ"),  # Lao
        ("မြန်မာ", "သူမြန်မာစာသင်တယ်", "မိုးရွာ"),  # Burmese
        ("ភាសាខ្មែរ", "ខ្ញុំរៀនភាសា\u200bខ្មែររាល់ថ្ងៃ", "ឆ្មាដេក"),  # Khmer, zero-width space
    ],
)
def test_fts5_bm25_finds_words_inside_unspaced_text(tmp_path, query, text, other):
    assert _search_new_index(tmp_path, [text, other], query) == [text]


def test_fts5_bm25_ranks_passages_for_an_unspaced_question(tmp_path):
    texts = ["ร้านหนังสืออยู่ข้างโรงเรียน", "ตลาดน้ำเปิดทุกวันเสาร์", "แมวนอนหลับบนเก้าอี้"]
    assert _search_new_index(tmp_path, texts, "ตลาดน้ำเปิดวันไหน")[0] == texts[1]


def test_fts5_bm25_ignores_variation_selectors_and_lone_marks(tmp_path):
    texts = ["step 1\ufe0f\u20e3 install", "unrelated"]
    assert _search_new_index(tmp_path, texts, "1") == texts[:1]
    assert _search_new_index(tmp_path, texts, "\u0301 \u093f") == []


def test_fts5_bm25_reads_and_updates_an_index_built_before_whole_word_marks(tmp_path):
    """An index with user_version 1 was tokenized without combining marks."""
    db_path = tmp_path / "version1.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE VIRTUAL TABLE bm25_passages USING fts5("
        "id UNINDEXED, text, tokenize='unicode61 remove_diacritics 2')"
    )
    conn.execute("PRAGMA user_version = 1")
    conn.execute("INSERT INTO bm25_passages VALUES ('hindi', 'यह किताब नई है')")
    conn.execute("INSERT INTO bm25_passages VALUES ('thai', 'ตลาด เปิดแล้ว')")
    conn.commit()
    conn.close()

    index = Fts5BM25Index(str(db_path))
    try:
        assert [result.id for result in index.search("किताब")] == ["hindi"]
        assert [result.id for result in index.search("ตลาด")] == ["thai"]
        index.update(["hindi"], [{"id": "new", "text": "किताब"}, {"id": "cjk", "text": "数据库"}])
        assert [result.id for result in index.search("किताब")] == ["new"]
        assert [result.id for result in index.search("数据")] == ["cjk"]
    finally:
        index.close()


def test_fts5_bm25_update_removes_only_the_given_ids(tmp_path):
    documents = [
        {"id": "twice", "text": "coral reefs grow"},
        {"id": "twice", "text": "coral islands"},
        {"id": "long", "text": "coral " + "sand and water " * 30},
        {"id": "kept", "text": "coral bleaching"},
        {"id": "ja", "text": "珊瑚の検索"},
    ]
    added = [{"id": "long", "text": "coral returns"}]
    updated = Fts5BM25Index(str(tmp_path / "updated.sqlite"))
    updated.fit(documents)
    updated.update(["twice", "long", "unknown"], added)
    rebuilt = Fts5BM25Index(str(tmp_path / "rebuilt.sqlite"))
    rebuilt.fit(documents[3:] + added)
    try:
        assert {result.id for result in updated.search("coral")} == {"kept", "long"}
        for query in ("coral", "検索"):
            # Equal scores also show that BM25 no longer counts the removed passages.
            assert [(hit.id, hit.score) for hit in updated.search(query)] == [
                (hit.id, hit.score) for hit in rebuilt.search(query)
            ]
    finally:
        updated.close()
        rebuilt.close()


def test_fts5_bm25_update_reads_the_passages_once(tmp_path):
    """FTS5 has no index on the ID, so looking up each removed ID alone reads every passage."""
    index = Fts5BM25Index(str(tmp_path / "passages.sqlite"))
    index.fit([{"id": str(i), "text": f"passage {i}"} for i in range(2000)])

    def steps(remove_ids):
        count = 0

        def progress():
            nonlocal count
            count += 1

        index._connect().set_progress_handler(progress, 100)
        index.update(remove_ids, [])
        return count

    try:
        one = steps(["0"])
        assert steps([str(i) for i in range(1, 101)]) < 10 * one
    finally:
        index.close()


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
