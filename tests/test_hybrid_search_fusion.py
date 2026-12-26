"""How ``LeannSearcher.search()`` fuses the vector list and the BM25 list for 0 < vector_weight < 1.

The vector backend is a mock that ranks passage 0 first, then 1, 2, ... (as in
``test_metadata_filter_topk.py``) and can pad a short list as a FAISS backend does; BM25 is the
index's real SQLite FTS5 table over the passage texts. The last test uses a real HNSW index.
"""

from unittest.mock import Mock

import numpy as np
import pytest

N_DOCS = 100
# Passage texts by position in the vector ranking; every other passage is "filler <i>".
# BM25 ranks "kudu": 96, 1, 98; "zebra": 97, 95; "stripes": 95 alone; "okapi": 5; "gnu": 0.
KEYWORD_TEXTS = {
    0: "gnu migration",
    1: "kudu herd",
    5: "okapi okapi",
    95: "zebra stripes",
    96: "kudu kudu kudu",
    97: "zebra zebra zebra",
    98: "a lone kudu walks along the dry river bed at dusk",
}


def _searcher(
    tmp_path,
    monkeypatch,
    lower_is_better=False,
    scale=1.0,
    n_docs=N_DOCS,
    found=None,
    backend_name="fusion-test",
    **backend_kwargs,
):
    from leann.api import BACKEND_REGISTRY, LeannBuilder, LeannSearcher

    backend = Mock()
    monkeypatch.setitem(BACKEND_REGISTRY, backend_name, backend)
    index_path = str(tmp_path / "fusion.leann")
    ids = [f"doc-{i}" for i in range(n_docs)]
    embeddings = np.zeros((n_docs, 2), dtype=np.float32)

    builder = LeannBuilder(backend_name=backend_name, dimensions=2, **backend_kwargs)
    for i in range(n_docs):
        builder.add_text(KEYWORD_TEXTS.get(i, f"filler {i}"), metadata={"group": i % 2})
    builder.build_index_from_arrays(index_path, ids, embeddings)

    def fake_search(query_embedding, top_k, **kwargs):
        top_k = min(top_k, n_docs)
        real = top_k if found is None else min(found, top_k)
        # An inner-product backend returns similarities, an l2 backend distances; both best first.
        step = [i / N_DOCS for i in range(real)]
        distances = [scale * d for d in (step if lower_is_better else [1.0 - s for s in step])]
        # A FAISS backend that finds fewer passages than asked pads the list with the label -1
        # and the float32 extreme on the worse side.
        sentinel = float(np.finfo(np.float32).max) * (1 if lower_is_better else -1)
        padding = top_k - real
        return {
            "labels": [ids[:real] + ["-1"] * padding],
            "distances": [distances + [sentinel] * padding],
        }

    backend.searcher.return_value.compute_query_embedding.return_value = embeddings[0]
    backend.searcher.return_value.search.side_effect = fake_search
    backend.searcher.return_value.search_among.return_value = None
    return LeannSearcher(index_path, enable_warmup=False, recompute_embeddings=False)


@pytest.fixture
def searcher(tmp_path, monkeypatch):
    with _searcher(tmp_path, monkeypatch) as s:
        yield s


def _ids(results):
    return [r.id for r in results]


def _hybrid_rankings(searcher):
    return [
        _ids(searcher.search(query, top_k=3, vector_weight=w))
        for query in ("zebra", "kudu")
        for w in (0.1, 0.5, 0.9)
    ]


def _candidates_asked(searcher):
    return searcher.backend_impl.search.call_args.args[1]


def test_balanced_weight_returns_the_head_of_both_lists(searcher):
    # doc-0 leads the vector list and doc-97 the BM25 list.
    results = searcher.search("zebra", top_k=2, vector_weight=0.5)

    assert set(_ids(results)) == {"doc-0", "doc-97"}


def test_weight_decides_which_list_leads(searcher):
    vector_heavy = searcher.search("zebra", top_k=1, vector_weight=0.9)
    keyword_heavy = searcher.search("zebra", top_k=1, vector_weight=0.1)

    assert _ids(vector_heavy) == ["doc-0"]
    assert _ids(keyword_heavy) == ["doc-97"]


def test_vector_heavy_weight_still_admits_a_strong_keyword_hit(searcher):
    # doc-5 is sixth in the vector list, below a top_k of 3, and the only BM25 hit for "okapi".
    results = searcher.search("okapi", top_k=3, vector_weight=0.7)

    assert "doc-5" in _ids(results)


def test_weaker_keyword_hit_keeps_its_share_of_the_bm25_weight(searcher):
    # doc-97 and doc-95 are the BM25 hits for "zebra"; neither is a vector candidate.
    results = searcher.search("zebra", top_k=2, vector_weight=0.3)

    assert set(_ids(results)) == {"doc-97", "doc-95"}


def test_passage_in_both_lists_outranks_a_single_list_leader(searcher):
    # doc-1 is second in both lists, below a top_k of 1; doc-0 leads the vector list and doc-96
    # the BM25 list.
    results = searcher.search("kudu", top_k=1, vector_weight=0.5)

    assert _ids(results) == ["doc-1"]


def test_single_keyword_hit_counts_like_a_list_leader(searcher):
    # doc-95 is the only BM25 hit for "stripes" and is absent from the vector list.
    results = searcher.search("stripes", top_k=3, vector_weight=0.5)

    assert set(_ids(results)[:2]) == {"doc-0", "doc-95"}


def test_passage_leading_both_lists_scores_one(searcher):
    # doc-0 leads the vector list and is the only BM25 hit for "gnu".
    results = searcher.search("gnu", top_k=3, vector_weight=0.5)

    assert _ids(results)[0] == "doc-0"
    assert results[0].score == pytest.approx(1.0)
    assert all(0.0 <= r.score <= 1.0 for r in results)


def test_fusion_ignores_the_scale_of_the_vector_scores(tmp_path, monkeypatch):
    with _searcher(tmp_path / "unit", monkeypatch) as unit:
        expected = _hybrid_rankings(unit)
    with _searcher(tmp_path / "large", monkeypatch, scale=1000.0) as large:
        assert _hybrid_rankings(large) == expected


@pytest.mark.parametrize(
    "backend_name,backend_kwargs",
    [
        ("fusion-test", {"distance_metric": "l2"}),
        # IVF uses l2 when the index records no metric.
        ("ivf", {}),
        # DiskANN returns L2 distances between the normalized vectors for cosine.
        ("diskann", {"distance_metric": "cosine"}),
    ],
    ids=["l2", "ivf-default", "diskann-cosine"],
)
def test_l2_index_fuses_like_an_inner_product_index(
    tmp_path, monkeypatch, backend_name, backend_kwargs
):
    # Both mocks rank the passages alike; the l2 one returns distances, lower is better.
    with _searcher(tmp_path / "ip", monkeypatch) as inner_product:
        expected = _hybrid_rankings(inner_product)
    with _searcher(
        tmp_path / "l2",
        monkeypatch,
        lower_is_better=True,
        backend_name=backend_name,
        **backend_kwargs,
    ) as l2:
        assert _hybrid_rankings(l2) == expected


def test_hybrid_candidates_go_beyond_top_k_within_complexity(searcher):
    # A pool of 50 within the default complexity of 64.
    searcher.search("zebra", top_k=3, vector_weight=0.5)
    assert _candidates_asked(searcher) == 50

    searcher.search("zebra", top_k=3, vector_weight=0.5, complexity=20)
    assert _candidates_asked(searcher) == 20

    searcher.search("zebra", top_k=3, vector_weight=0.5, complexity=2)
    assert _candidates_asked(searcher) == 3


def test_equal_vector_scores_leave_the_order_to_bm25(tmp_path, monkeypatch):
    with _searcher(tmp_path, monkeypatch, scale=0.0) as flat:
        results = flat.search("kudu", top_k=2, vector_weight=0.5)

    assert _ids(results)[0] == "doc-1"


def test_query_without_keyword_hits_keeps_the_vector_order(searcher):
    results = searcher.search("unicorn", top_k=3, vector_weight=0.5)

    assert _ids(results) == ["doc-0", "doc-1", "doc-2"]


def test_single_candidate_per_list(searcher):
    results = searcher.search("zebra", top_k=1, vector_weight=0.6, complexity=1)

    assert _candidates_asked(searcher) == 1
    assert _ids(results) == ["doc-0"]


def test_top_k_beyond_the_index_returns_every_passage(tmp_path, monkeypatch):
    with _searcher(tmp_path, monkeypatch, n_docs=5) as small:
        results = small.search("kudu", top_k=10, vector_weight=0.5)
        assert _candidates_asked(small) == 5

    assert sorted(_ids(results)) == [f"doc-{i}" for i in range(5)]


def test_padded_vector_list_scales_from_its_last_real_passage(tmp_path, monkeypatch):
    # The backend finds 20 passages and pads the list to the 50 asked, as IVF does once removals
    # have emptied the lists it probes; "unicorn" has no BM25 hit.
    with _searcher(
        tmp_path, monkeypatch, lower_is_better=True, found=20, distance_metric="l2"
    ) as padded:
        results = padded.search("unicorn", top_k=20, vector_weight=0.5)

    assert _ids(results) == [f"doc-{i}" for i in range(20)]
    assert results[0].score == pytest.approx(0.5)
    assert results[-1].score == pytest.approx(0.0)


def test_vector_list_of_padding_only_leaves_the_bm25_ranking(tmp_path, monkeypatch):
    with _searcher(tmp_path, monkeypatch, lower_is_better=True, found=0) as padded:
        results = padded.search("kudu", top_k=3, vector_weight=0.5)

    assert _ids(results) == ["doc-96", "doc-1", "doc-98"]


def test_end_points_search_a_single_list(searcher):
    vector = searcher.search("zebra", top_k=3, vector_weight=1.0)
    assert _ids(vector) == ["doc-0", "doc-1", "doc-2"]
    assert _candidates_asked(searcher) == 3

    searcher.backend_impl.search.reset_mock()
    keyword = searcher.search("kudu", top_k=3, vector_weight=0.0)
    assert _ids(keyword) == ["doc-96", "doc-1", "doc-98"]
    searcher.backend_impl.search.assert_not_called()


def test_filtered_hybrid_search_fills_top_k(searcher):
    results = searcher.search(
        "zebra", top_k=3, vector_weight=0.5, metadata_filters={"group": {"==": 1}}
    )

    assert len(results) == 3
    assert all(r.metadata["group"] == 1 for r in results)


# Embeddings for the test below, so that it needs no model: the two apples passages are nearest
# to the query "apples", the quantum passage farthest.
APPLES_VECTORS = {
    "apples": [1.0, 0.0, 0.0],
    "apples are red fruit grown in orchards": [0.9, 0.3, 0.0],
    "oranges are citrus fruit full of vitamin c": [0.3, 0.9, 0.0],
    "the quantum chromodynamics of gluon confinement": [0.0, 0.0, 1.0],
    "apples and oranges are both fruit": [0.8, 0.6, 0.0],
}


def test_l2_hnsw_index_ranks_the_apples_passages_above_the_quantum_one(tmp_path, monkeypatch):
    # An l2 index returns distances, so fusion that took them as similarities ranked the
    # farthest passage, the quantum one, first.
    import leann.api as api
    import leann.embedding_compute as embedding_compute
    from leann.api import LeannBuilder, LeannSearcher

    def embed(texts, *args, **kwargs):
        return np.array([APPLES_VECTORS[text] for text in texts], dtype=np.float32)

    monkeypatch.setattr(api, "compute_embeddings", embed)
    monkeypatch.setattr(embedding_compute, "compute_embeddings", embed)
    index_path = str(tmp_path / "apples.leann")
    builder = LeannBuilder(
        backend_name="hnsw",
        dimensions=3,
        distance_metric="l2",
        is_compact=False,
        is_recompute=False,
    )
    for text in list(APPLES_VECTORS)[1:]:
        builder.add_text(text)
    builder.build_index(index_path)

    with LeannSearcher(index_path, enable_warmup=False, recompute_embeddings=False) as searcher:
        texts = [r.text for r in searcher.search("apples", top_k=4, vector_weight=0.5)]

    quantum = texts.index("the quantum chromodynamics of gluon confinement")
    assert texts.index("apples are red fruit grown in orchards") < quantum
    assert texts.index("apples and oranges are both fruit") < quantum
