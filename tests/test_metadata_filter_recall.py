"""A filtered search returns the best of all matching passages, on real indexes.

The passages lie in 20 "files" of 100, sorted by their distance from the query, and every filter
below matches passages that a graph search for the query does not reach. The expected results come
from an exact scan of the matching passages. Recompute indexes use the real embedding server with
the model-free embedder of ``tests/support/vector_text_hnsw_server.py``.
"""

import json
import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")

from leann.metadata_filter import MetadataFilterEngine

FILES, PER_FILE = 20, 100
N = FILES * PER_FILE
IDS = [f"doc-{i * 7 % N}" for i in range(N)]  # neither sequential nor equal to the labels


def _make_vectors():
    rng = np.random.default_rng(0)
    angle = np.repeat(np.linspace(0, 0.9 * np.pi, FILES), PER_FILE)[:, None]
    side = np.repeat(rng.normal(size=(FILES, 3)), PER_FILE, axis=0)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    vectors = np.hstack([np.cos(angle), np.sin(angle) * side]) + 0.05 * rng.normal(size=(N, 4))
    return (vectors * rng.uniform(0.5, 1.5, size=(N, 1))).astype(np.float32)


VECTORS = _make_vectors()
QUERY = np.array([1.5, 0, 0, 0], dtype=np.float32)  # not normalized
# "pick" numbers the 1,000 passages of the far files in random order; the near ones come after.
PICK = np.concatenate([np.arange(1000, N), np.random.default_rng(1).permutation(1000)])
METADATA = [{"file": i // PER_FILE, "pick": int(PICK[i])} for i in range(N)]
WORDS = [f"{'kudu ' * (1 + i % 3) if i % 2 else 'zebra '}{'grass ' * (i % 5)}" for i in range(N)]

ONE = {"pick": {"<": 1}}
FIVE = {"pick": {"<": 5}}
FIFTY = {"pick": {"<": 50}}
ONE_FILE = {"file": {"==": 17}}
MOST = {"file": {">=": 5}}  # 1,500 passages, more than a search of complexity 64 visits
NEAR = {"pick": {">=": 1000}}  # the 1,000 passages of the near files


def _matches(filters):
    [(field, spec)] = filters.items()
    values = np.array([m[field] for m in METADATA])
    [(operator, value)] = spec.items()
    return {"<": values < value, "==": values == value, ">=": values >= value}[operator]


def _exact(metric, filters, top_k):
    """The best top_k matching passages as [(id, score)], by scoring all of them."""
    vectors, query = VECTORS, QUERY
    if metric == "l2":
        scores = np.square(vectors - query).sum(axis=1)
    else:
        if metric == "cosine":
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            query = query / np.linalg.norm(query)
        scores = vectors @ query
    order = np.argsort(scores if metric == "l2" else -scores)
    return [(IDS[i], float(scores[i])) for i in order[_matches(filters)[order]][:top_k]]


def _same(results, expected):
    assert [r.id for r in results] == [passage_id for passage_id, _ in expected]
    assert [r.score for r in results] == pytest.approx([s for _, s in expected], abs=1e-5)


def _build(path, metric, texts, vectors=VECTORS, ids=IDS, metadata=METADATA, **options):
    from leann.api import LeannBuilder

    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=4,
        distance_metric=metric,
        **options,
    )
    for text, fields in zip(texts, metadata):
        builder.add_text(text, metadata=dict(fields))
    builder.build_index_from_arrays(str(path), list(ids), vectors)
    return str(path)


def _stored(path):
    from leann.api import LeannSearcher

    searcher = LeannSearcher(path, enable_warmup=False, recompute_embeddings=False)
    backend = cast(Any, searcher.backend_impl)
    backend.compute_query_embedding = lambda *args, **kwargs: QUERY[None].copy()
    return searcher


@pytest.fixture(scope="module")
def server_env(tmp_path_factory):
    """Run the real embedding server on texts that spell out their vectors, and count the texts."""
    from leann import searcher_base
    from leann.embedding_server_manager import EmbeddingServerManager

    log = tmp_path_factory.mktemp("log") / "embedded.log"
    support = str(Path(__file__).resolve().parent / "support")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHONPATH", support + os.pathsep + os.environ.get("PYTHONPATH", ""))
        patch.setenv("LEANN_TEST_EMBED_LOG", str(log))
        patch.setattr(
            searcher_base,
            "EmbeddingServerManager",
            lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
        )
        yield log


def _recompute(path):
    from leann.api import LeannSearcher

    return LeannSearcher(path, enable_warmup=False, use_daemon=False)


def _text(vector):
    return ",".join(repr(float(x)) for x in vector)


VECTOR_TEXTS = [_text(v) for v in VECTORS]


def _record_checks(searcher, monkeypatch):
    """Collect how many passages each filter is checked on, None for all."""
    checked, matching_ids = [], searcher.passage_manager.matching_ids

    def record(filters, among=None):
        checked.append(among if among is None else len(among))
        return matching_ids(filters, among)

    monkeypatch.setattr(searcher.passage_manager, "matching_ids", record)
    return checked


@pytest.fixture(
    scope="module",
    params=[
        "stored-mips",
        "stored-cosine",
        "stored-l2",
        "compact-mips",
        "pruned-cosine",
        "compact-l2",
    ],
)
def index(request, tmp_path_factory):
    layout, metric = request.param.split("-")
    path = tmp_path_factory.mktemp(request.param) / "docs.leann"
    if layout == "stored":
        options = {"is_recompute": False, "is_compact": False}
        searcher = _stored(_build(path, metric, WORDS, **options))
    else:
        request.getfixturevalue("server_env")
        options = {"is_recompute": True, "is_compact": layout == "compact"}
        searcher = _recompute(_build(path, metric, VECTOR_TEXTS, **options))
    with searcher:
        yield searcher, metric


@pytest.mark.parametrize(
    "filters",
    [ONE, FIVE, FIFTY, ONE_FILE, MOST],
    ids=["one-match", "five-matches", "fifty-matches", "one-file", "most-files"],
)
def test_filtered_search_equals_an_exact_scan_of_the_matches(index, filters):
    searcher, metric = index
    # A filter with one or five matches cannot fill a top_k of 8.
    results = searcher.search(_text(QUERY), top_k=8, metadata_filters=filters)

    _same(results, _exact(metric, filters, 8))


def test_a_passage_has_the_same_score_with_and_without_a_filter(index):
    searcher, metric = index
    best = searcher.search(_text(QUERY), top_k=1)[0]
    filters = {"id": {"==": best.id}}

    assert [r.id for r in searcher.search(_text(QUERY), metadata_filters=filters)] == [best.id]
    assert searcher.search(_text(QUERY), metadata_filters=filters)[0].score == pytest.approx(
        best.score, abs=1e-6
    )


def test_only_the_passages_a_search_needs_are_embedded(tmp_path, server_env):
    server_env.unlink(missing_ok=True)

    def embedded():
        return sum(int(n) for n in server_env.read_text().split()) if server_env.exists() else 0

    path = _build(tmp_path / "docs.leann", "cosine", VECTOR_TEXTS, is_recompute=True)
    with _recompute(path) as searcher:
        assert searcher.search(_text(QUERY), metadata_filters={"file": {"==": 99}}) == []
        assert searcher.backend_impl.embedding_server_manager.server_process is None

        assert len(searcher.search(_text(QUERY), metadata_filters=FIVE)) == 5
        assert embedded() == 1 + 5  # the query and the matches

        near = {"file": {"<": 15}}  # the walk of an ordinary search finds enough of these
        assert len(searcher.search(_text(QUERY), metadata_filters=near)) == 5
        filtered = embedded()
        assert filtered < 1000
        searcher.search(_text(QUERY), vector_weight=0.5, metadata_filters=near)
        searcher.search(_text(QUERY))
        assert embedded() == filtered


def test_a_recompute_index_reads_every_passage_only_when_few_may_match(
    tmp_path, server_env, monkeypatch
):
    path = _build(tmp_path / "docs.leann", "cosine", VECTOR_TEXTS, is_recompute=True)
    with _recompute(path) as searcher:
        checked = _record_checks(searcher, monkeypatch)
        sample = N // (N // 1000)

        near = {"file": {"<": 15}}
        _same(searcher.search(_text(QUERY), metadata_filters=near), _exact("cosine", near, 5))
        assert checked == [sample, 64]

        checked.clear()
        searcher.search(_text(QUERY), vector_weight=0.5, metadata_filters=near)
        assert checked[:2] == [sample, 64]

        checked.clear()  # half of all match, so 2 * 3 of 12 should, but they are the farthest half
        far = {"file": {">=": 10}}
        results = searcher.search(_text(QUERY), top_k=3, complexity=8, metadata_filters=far)
        _same(results, _exact("cosine", far, 3))
        assert checked == [sample, 12, None]

        checked.clear()
        _same(searcher.search(_text(QUERY), metadata_filters=FIFTY), _exact("cosine", FIFTY, 5))
        assert checked == [sample, None]

        checked.clear()  # the matches are known now
        _same(searcher.search(_text(QUERY), metadata_filters=FIFTY), _exact("cosine", FIFTY, 5))
        assert checked == []


def test_a_passage_that_cannot_be_embedded_is_no_result(tmp_path, server_env):
    texts = ["0,1,0,0", "", "1,0,0,0"]  # the server cannot embed an empty text
    vectors = np.array([[0, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    metadata = [{"group": "a"}, {"group": "a", "empty": "yes"}, {"group": "b"}]
    path = _build(tmp_path / "docs.leann", "mips", texts, vectors, "xyz", metadata)
    with _recompute(path) as searcher:
        results = searcher.search("1,0,0,0", metadata_filters={"group": {"==": "a"}})
        assert [(r.id, r.score) for r in results] == [("x", 0.0)]

        with pytest.raises(RuntimeError, match="1 of 1 passages have no embedding"):
            searcher.search("1,0,0,0", metadata_filters={"empty": {"==": "yes"}})


def test_an_index_that_needs_recompute_still_says_so(tmp_path):
    path = _build(tmp_path / "docs.leann", "mips", VECTOR_TEXTS, is_recompute=True)
    with _stored(path) as searcher:
        with pytest.raises(RuntimeError, match="Recompute is required"):
            searcher.search("q", metadata_filters=FIVE)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    path = tmp_path_factory.mktemp("stored") / "docs.leann"
    with _stored(_build(path, "cosine", WORDS, is_recompute=False, is_compact=False)) as searcher:
        yield searcher


@pytest.mark.parametrize(
    "filters", [FIVE, ONE_FILE, MOST], ids=["five-matches", "one-file", "most-files"]
)
def test_a_backend_that_only_searches_widens_its_search(stored, monkeypatch, filters):
    """DiskANN and FlashLib have no search_among(); HNSW without its own stands in for them."""
    monkeypatch.setattr(stored.backend_impl, "search_among", lambda *args, **kwargs: None)
    results = stored.search("q", top_k=5, metadata_filters=filters)

    _same(results, _exact("cosine", filters, 5))


def test_hnsw_leaves_many_matches_to_the_graph_search(stored):
    among = stored.backend_impl.search_among
    query = QUERY[None]

    assert among(query, set(IDS[:960]), 5, complexity=64) is not None
    assert among(query, set(IDS[:961]), 5, complexity=64) is None
    assert among(query, set(IDS[:961]), 5, complexity=128) is not None


@pytest.fixture
def checked(stored, monkeypatch):
    monkeypatch.setattr(stored.passage_manager, "_last_filter", None)
    return _record_checks(stored, monkeypatch)


def test_stored_vectors_are_searched_before_every_passage_is_read(stored, checked):
    _same(stored.search("q", top_k=5, metadata_filters=NEAR), _exact("cosine", NEAR, 5))
    assert checked == [64]

    # Three of these four are among the 64 nearest, which is not enough for a top_k of 4.
    ranking = _exact("cosine", {"file": {">=": 0}}, N)
    some = [ranking[i] for i in (0, 1, 2, N - 1)]
    filters = {"id": {"in": [passage_id for passage_id, _ in some]}}
    _same(stored.search("q", top_k=4, metadata_filters=filters), some)
    assert checked == [64, 64, None]


def test_the_search_of_stored_vectors_widens_while_that_is_cheap(stored, checked):
    ranking = _exact("cosine", {"file": {">=": 0}}, N)

    def search(positions):
        some = [ranking[i] for i in positions]
        filters = {"id": {"in": [passage_id for passage_id, _ in some]}}
        _same(stored.search("q", top_k=2, complexity=8, metadata_filters=filters), some)

    search([0, 20])
    assert checked == [8, 32]
    checked.clear()
    search([0, 40])  # 128 passages would be more than one in 32
    assert checked == [8, 32, None]
    checked.clear()
    search([0, 40])  # the matches are known now
    assert checked == []


def test_stored_vectors_are_searched_first_when_asked_to_recompute(stored, checked, monkeypatch):
    """The searcher's default is to recompute, whatever the index holds."""
    monkeypatch.setattr(stored, "recompute_embeddings", True)
    monkeypatch.setattr(stored.backend_impl, "_ensure_server_running", lambda *args, **kwargs: 1)

    _same(stored.search("q", top_k=5, metadata_filters=NEAR), _exact("cosine", NEAR, 5))
    assert checked == [64]


def test_keyword_search_reads_only_passages_with_the_keywords(stored, checked):
    filters = {"text": {"contains": "zebra"}}  # no passage has both words

    assert stored.search("kudu", top_k=5, vector_weight=0.0, metadata_filters=filters) == []
    assert checked == [20, 80, 320, N // 2]


def _keyword_ranking(searcher, filters):
    keep = {IDS[i] for i in np.flatnonzero(_matches(filters))}
    everything = searcher.search("kudu", top_k=N, vector_weight=0.0)
    return [(r.id, r.score) for r in everything if r.id in keep]


@pytest.mark.parametrize("filters", [FIVE, FIFTY, MOST])
def test_keyword_search_ranks_the_matches_only(stored, filters):
    results = stored.search("kudu", top_k=5, vector_weight=0.0, metadata_filters=filters)

    _same(results, _keyword_ranking(stored, filters)[:5])


def test_keyword_search_goes_on_until_enough_matches_are_found(stored):
    """The matches hold the most "grass", so they come last among the passages with "kudu"."""
    results = stored.search(
        "kudu", top_k=5, vector_weight=0.0, metadata_filters={"text": {"contains": "grass " * 4}}
    )

    everything = stored.search("kudu", top_k=N, vector_weight=0.0)
    assert not any("grass " * 4 in r.text for r in everything[:20])
    _same(results, [(r.id, r.score) for r in everything if "grass " * 4 in r.text][:5])


def _fused(vector, keyword):
    """The best five of two rankings, each scaled to [0, 1] and weighted by one half."""
    worst, best = vector[-1][1], vector[0][1]
    scores = {i: 0.5 * (score - worst) / (best - worst) for i, score in vector}
    for i, score in keyword:
        scores[i] = scores.get(i, 0.0) + 0.5 * score / keyword[0][1]
    return sorted(scores.items(), key=lambda item: -item[1])[:5]


def test_hybrid_search_scales_the_scores_of_the_matches_only(stored):
    results = stored.search("kudu", top_k=5, vector_weight=0.5, metadata_filters=ONE_FILE)

    vector = _exact("cosine", ONE_FILE, 50)
    _same(results, _fused(vector, _keyword_ranking(stored, ONE_FILE)[:50]))


def test_hybrid_search_takes_fewer_than_50_vector_hits_if_that_saves_a_search(stored, checked):
    ranking = _exact("cosine", {"file": {">=": 0}}, N)
    vector = ranking[:40:4]  # these ten are found by the first search
    ids = [passage_id for passage_id, _ in vector + ranking[1000:1100]]
    filters = {"id": {"in": ids}}
    results = stored.search("kudu", top_k=5, vector_weight=0.5, metadata_filters=filters)

    assert checked[0] == 64
    assert None not in checked
    keyword = [(r.id, r.score) for r in stored.search("kudu", top_k=N, vector_weight=0.0)]
    _same(results, _fused(vector, [hit for hit in keyword if hit[0] in ids][:50]))


@pytest.mark.parametrize("others", [{}, ONE_FILE], ids=["score-only", "with-a-file"])
def test_a_filter_on_the_score_applies_to_the_ranked_passages(stored, others):
    ranking = _exact("cosine", others or {"file": {">=": 0}}, 20)
    below = {"score": {"<": ranking[7][1] - 1e-6}}
    results = stored.search("q", top_k=3, metadata_filters={**others, **below})

    _same(results, ranking[8:11])


def test_another_filter_on_the_same_searcher_is_evaluated_again(stored):
    filters = {"file": {"==": 12}}  # a filter that no other test leaves behind
    first = stored.search("q", metadata_filters=filters)
    known = stored.passage_manager.matching_ids(filters)
    assert stored.passage_manager.matching_ids({"file": {"==": 12}}) is known

    filters["file"]["=="] = 13
    _same(stored.search("q", metadata_filters=filters), _exact("cosine", filters, 5))
    ones = stored.passage_manager.matching_ids({"file": {"==": 1}})
    assert stored.passage_manager.matching_ids({"file": {"==": True}}) is not ones
    filters["file"]["=="] = 12
    assert stored.search("q", metadata_filters=filters) == first


@pytest.mark.parametrize("operator", ["in", "not_in"])
def test_a_long_list_is_not_compared_value_by_value(stored, checked, monkeypatch, operator):
    ranking = _exact("cosine", {"file": {">=": 0}}, N)
    ids = [passage_id for passage_id, _ in ranking]
    values = {"in": [*range(N), ids[-1]], "not_in": ids[:-1]}[operator]
    read, as_decimal = [], MetadataFilterEngine._as_decimal
    monkeypatch.setattr(
        MetadataFilterEngine,
        "_as_decimal",
        staticmethod(lambda value: read.append(value) or as_decimal(value)),
    )

    filters = {"id": {operator: values}}
    _same(stored.search("q", top_k=1, metadata_filters=filters), ranking[-1:])
    assert checked == [64, None]
    assert len(read) < 10 * N  # not 64 * N, let alone N * N

    read.clear()
    results = [{"id": passage_id} for passage_id in IDS]
    engine = stored.passage_manager.filter_engine
    assert engine.apply_filters(results, filters) == [{"id": ids[-1]}]
    assert len(read) < 10 * N


def test_matches_in_every_passage_file_are_found(tmp_path):
    path = _build(tmp_path / "docs.leann", "cosine", WORDS, is_recompute=False, is_compact=False)

    passages = Path(f"{path}.passages.jsonl").read_bytes().splitlines(keepends=True)
    sources = []
    for part, lines in enumerate((passages[:1850], passages[1850:])):
        data, offsets = tmp_path / f"part{part}.jsonl", tmp_path / f"part{part}.idx"
        data.write_bytes(b"".join(lines))
        starts = np.cumsum([0] + [len(line) for line in lines[:-1]]).tolist()
        ids = [json.loads(line)["id"] for line in lines]
        offsets.write_bytes(pickle.dumps(dict(zip(ids, starts))))
        sources.append({"type": "jsonl", "path": str(data), "index_path": str(offsets)})
    meta_path = Path(f"{path}.meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "passage_sources": sources}), encoding="utf-8")

    with _stored(path) as searcher:
        results = searcher.search("q", top_k=5, metadata_filters=FIVE)
    _same(results, _exact("cosine", FIVE, 5))


def test_an_index_without_an_id_map_uses_its_labels(tmp_path):
    ids = [str(i) for i in range(N)]
    options = {"is_recompute": False, "is_compact": False}
    path = _build(tmp_path / "docs.leann", "cosine", WORDS, ids=ids, **options)
    (tmp_path / "docs.ids.txt").unlink()

    with _stored(path) as searcher:
        results = searcher.search("q", top_k=5, metadata_filters=ONE_FILE)
    assert [IDS[int(r.id)] for r in results] == [i for i, _ in _exact("cosine", ONE_FILE, 5)]


@pytest.mark.parametrize("recompute", [False, True])
def test_a_search_without_matches_is_in_the_query_log(tmp_path, monkeypatch, recompute):
    monkeypatch.setenv("LEANN_QUERY_LOG", str(tmp_path / "queries.jsonl"))
    options = {"is_recompute": recompute, "is_compact": False}
    path = _build(tmp_path / "docs.leann", "cosine", WORDS, **options)
    with _recompute(path) if recompute else _stored(path) as searcher:
        assert searcher.search("nothing", metadata_filters={"file": {"==": 99}}) == []

    entry = json.loads((tmp_path / "queries.jsonl").read_text())
    assert (entry["query"], entry["results"]) == ("nothing", [])


def test_a_faulty_filter_is_reported_once(tmp_path, caplog):
    path = _build(tmp_path / "docs.leann", "cosine", WORDS, is_recompute=False, is_compact=False)
    caplog.clear()

    with _stored(path) as searcher:
        assert searcher.search("q", metadata_filters={"file": {"in": 17}}) == []
        assert [r.levelname for r in caplog.records] == ["WARNING"]
        assert "'in' operator requires a list" in caplog.text


def test_an_index_updated_after_it_was_opened_is_reported(tmp_path):
    """Without an error, every passage that moved would be missing from the results."""
    path = _build(tmp_path / "docs.leann", "cosine", WORDS, is_recompute=False, is_compact=False)

    with _stored(path) as searcher:
        passages = Path(f"{path}.passages.jsonl")
        passages.write_bytes(passages.read_bytes().replace(b'"text": "', b'"text": "longer ', 1))
        with pytest.raises(RuntimeError, match="new LeannSearcher"):
            searcher.search("q", metadata_filters=ONE_FILE)


# Runs in a fresh interpreter, as in test_ivf_small_corpus.py: it must load only the FAISS of the
# IVF backend.
IVF_SEARCH = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    from leann.api import LeannBuilder, LeannSearcher

    path, metric = sys.argv[1:]
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((1000, 8)).astype(np.float32)
    query = rng.standard_normal((1, 8)).astype(np.float32)
    builder = LeannBuilder("ivf", embedding_model="none", dimensions=8, distance_metric=metric)
    for i in range(1000):
        builder.add_text(f"passage {i}", metadata={"number": i})
    builder.build_index_from_arrays(path, [f"doc-{i}" for i in range(1000)], vectors)

    if metric == "cosine":
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        scores = vectors @ (query[0] / np.linalg.norm(query))
    else:
        scores = vectors @ query[0] if metric == "mips" else np.square(vectors - query).sum(axis=1)
    searcher = LeannSearcher(path, enable_warmup=False)  # asks to recompute, which IVF ignores
    searcher.backend_impl._ensure_server_running = lambda *args, **kwargs: None
    searcher.backend_impl.compute_query_embedding = lambda *args, **kwargs: query
    searcher.passage_manager.matching_share = None  # needed only where a search embeds passages
    for matches in (3, 20):
        # Five of the 100 lists are probed at this complexity, and few of their passages match.
        found = searcher.search(
            "q", top_k=5, complexity=4, metadata_filters={"number": {"<": matches}}
        )
        order = np.argsort(scores[:matches] * (1 if metric == "l2" else -1))[:5]
        assert [r.id for r in found] == [f"doc-{i}" for i in order], (matches, found)
        assert np.allclose([r.score for r in found], scores[order], atol=1e-5)
    """
)


@pytest.mark.parametrize("metric", ["l2", "mips", "cosine"])
def test_ivf_finds_matches_in_every_list(tmp_path, metric):
    pytest.importorskip("leann_backend_ivf")
    result = subprocess.run(
        [sys.executable, "-c", IVF_SEARCH, str(tmp_path / "ivf.leann"), metric],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
