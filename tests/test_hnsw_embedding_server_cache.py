"""The HNSW embedding server keeps the passage embeddings it computed and answers repeats from them.

The server runs as ``tests/support/vector_text_hnsw_server.py``: each passage text spells out its own
embedding, and ``LEANN_TEST_EMBED_LOG`` records how many texts each embedding call received. The
vectors have small integer components, so every distance is exact whatever order a dot product sums in.
"""

import os
import shutil
import sys
from pathlib import Path

import msgpack
import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")
zmq = pytest.importorskip("zmq")

SUPPORT = str(Path(__file__).resolve().parent / "support")
PASSAGES = ["1,0,0,0", "0,2,0,0", "0,0,3,0", "0,0,0,4", "1,1,0,0", "", "2,0,0,1", "nan,0,0,0"]
EMPTY = 5  # the label whose passage has no text
NON_FINITE = 7  # the label whose passage embeds to NaN


def _vector(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split(",")], dtype=np.float32)


def _build(index_path: Path, texts: list[str], distance_metric: str = "mips") -> None:
    from leann.api import LeannBuilder

    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=4,
        distance_metric=distance_metric,
        is_recompute=True,
        is_compact=False,
    )
    for text in texts:
        builder.add_text(text)
    vectors = np.stack([_vector(t) if t else np.ones(4, np.float32) for t in texts])
    vectors[~np.isfinite(vectors).all(axis=1)] = 1.0  # the graph needs finite rows
    builder.build_index_from_arrays(str(index_path), [str(i) for i in range(len(texts))], vectors)


@pytest.fixture
def vector_text_env(tmp_path, monkeypatch):
    """Run the real server with the model-free embedder; return the file its embed calls go to."""
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", SUPPORT + (os.pathsep + existing if existing else ""))
    log = tmp_path / "embedded.log"
    monkeypatch.setenv("LEANN_TEST_EMBED_LOG", str(log))
    return log


class Client:
    def __init__(self, meta_path: Path, distance_metric: str, log: Path):
        from leann.embedding_server_manager import EmbeddingServerManager

        self.log = log
        self.manager = EmbeddingServerManager("vector_text_hnsw_server")
        started, port = self.manager.start_server(
            port=5590,
            model_name="vector-text",
            passages_file=str(meta_path),
            distance_metric=distance_metric,
            use_daemon=False,
            enable_warmup=False,
        )
        assert started
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, 30000)
        self.socket.connect(f"tcp://127.0.0.1:{port}")
        self.read = 0

    def _call(self, request):
        self.socket.send(msgpack.packb(request))
        return msgpack.unpackb(self.socket.recv())

    def distances(self, ids: list[int], query: list[float]) -> list[float]:
        return self._call([ids, query])[0]

    def embeddings(self, ids: list[int]) -> np.ndarray:
        dims, flat = self._call([ids])
        return np.array(flat, dtype=np.float32).reshape(dims)

    def embedded(self) -> list[int]:
        """Texts per embedding call since the last time this was asked."""
        lines = self.log.read_text().split() if self.log.exists() else []
        new, self.read = lines[self.read :], len(lines)
        return [int(n) for n in new]

    def close(self):
        self.socket.close(0)
        self.context.term()
        self.manager.stop_server()


@pytest.fixture
def client(tmp_path, vector_text_env):
    _build(tmp_path / "docs.leann", PASSAGES)
    c = Client(tmp_path / "docs.leann.meta.json", "mips", vector_text_env)
    yield c
    c.close()


def _mips(ids: list[int], query: list[float]) -> list[float]:
    return [-float(_vector(PASSAGES[i]) @ np.asarray(query, np.float32)) for i in ids]


def test_a_repeated_distance_request_embeds_nothing_and_returns_the_same_distances(client):
    query = [1.0, 2.0, 3.0, 4.0]
    first = client.distances([0, 1, 2], query)
    second = client.distances([0, 1, 2], query)

    assert first == second == _mips([0, 1, 2], query)
    assert client.embedded() == [3]


def test_a_partly_cached_request_embeds_only_the_new_labels_once(client):
    query = [1.0, 2.0, 3.0, 4.0]
    client.distances([0, 1], query)
    ids = [2, 0, 3, 1, 2, 3]

    assert client.distances(ids, query) == _mips(ids, query)
    assert client.embedded() == [2, 2]


def test_the_distance_and_embedding_requests_share_the_cache(client):
    query = [1.0, 2.0, 3.0, 4.0]
    fetched = client.embeddings([0, 1])
    assert client.distances([1, 0], query) == _mips([1, 0], query)
    client.distances([2, 3], query)
    np.testing.assert_array_equal(client.embeddings([3, 2]), [_vector(PASSAGES[i]) for i in (3, 2)])

    np.testing.assert_array_equal(fetched, [_vector(PASSAGES[i]) for i in (0, 1)])
    assert client.embedded() == [2, 2]


def test_a_missing_passage_or_empty_text_keeps_its_reply_on_every_request(client):
    query = [1.0, 1.0, 1.0, 1.0]
    for _ in range(2):
        distances = client.distances([0, EMPTY, 99], query)
        rows = client.embeddings([EMPTY, 0, 99])

        assert distances == [_mips([0], query)[0], 1e9, 1e9]
        np.testing.assert_array_equal(rows, [np.zeros(4), _vector(PASSAGES[0]), np.zeros(4)])
    assert all(n == 1 for n in client.embedded())


def test_a_non_finite_embedding_is_embedded_again_on_every_request(client):
    query = [1.0, 1.0, 1.0, 1.0]
    for _ in range(2):
        distances = client.distances([0, NON_FINITE], query)
        rows = client.embeddings([NON_FINITE, 0])

        assert distances[0] == _mips([0], query)[0] and np.isnan(distances[1])
        assert rows.shape == (0, 4)  # the by-id handler answers no rows when one is not finite
    assert client.embedded() == [2, 1, 1, 1]


def test_a_cosine_server_caches_the_normalised_vector(tmp_path, vector_text_env):
    _build(tmp_path / "docs.leann", PASSAGES, distance_metric="cosine")
    client = Client(tmp_path / "docs.leann.meta.json", "cosine", vector_text_env)
    try:
        query = [1.0, 0.0, 0.0, 0.0]
        first = client.distances([2, 0, 6], query)
        second = client.distances([2, 0, 6], query)
        rows = client.embeddings([6])
    finally:
        client.close()

    expected = np.array([0.0, -1.0, -2.0 / np.sqrt(5.0)])
    assert first == second
    np.testing.assert_allclose(np.array(first), expected, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), [1.0], rtol=1e-6)
    assert client.embedded() == [3]


def test_a_bound_of_zero_keeps_nothing(tmp_path, vector_text_env, monkeypatch):
    monkeypatch.setenv("LEANN_HNSW_EMBEDDING_CACHE_MB", "0")
    _build(tmp_path / "docs.leann", PASSAGES)
    client = Client(tmp_path / "docs.leann.meta.json", "mips", vector_text_env)
    try:
        query = [1.0, 2.0, 3.0, 4.0]
        assert client.distances([0, 1], query) == client.distances([0, 1], query)
    finally:
        client.close()

    assert client.embedded() == [2, 2]


def test_the_cache_evicts_the_least_recently_used_vectors_within_its_bound():
    from leann_backend_hnsw.hnsw_embedding_server import PassageEmbeddingCache

    vector = np.zeros(4, dtype=np.float32)  # 16 bytes
    cache = PassageEmbeddingCache(max_bytes=3 * vector.nbytes)
    for label in range(3):
        cache.put(label, vector.copy())
    assert cache.get(0) is not None  # 0 is now the most recently used
    cache.put(3, vector.copy())

    assert cache.get(1) is None
    assert [label for label in (0, 2, 3) if cache.get(label) is not None] == [0, 2, 3]
    assert len(cache) == 3 and cache.nbytes == 3 * vector.nbytes

    cache.put(0, vector.copy())  # a held label: counted once, and now the most recently used
    assert len(cache) == 3 and cache.nbytes == 3 * vector.nbytes
    cache.put(4, vector.copy())
    assert cache.get(2) is None and cache.get(0) is not None

    small = PassageEmbeddingCache(max_bytes=vector.nbytes - 1)
    small.put(0, vector)
    assert len(small) == 0 and small.nbytes == 0


def _random_texts(n: int, seed: int) -> list[str]:
    rows = np.random.default_rng(seed).integers(0, 10, size=(n, 4))
    return [",".join(str(v) for v in row) for row in rows]


@pytest.fixture
def searcher_servers(monkeypatch, vector_text_env):
    """Searchers and update_index() start the model-free server too."""
    import leann.api as api
    from leann import searcher_base
    from leann.embedding_server_manager import EmbeddingServerManager

    def manager(backend_module_name):
        return EmbeddingServerManager("vector_text_hnsw_server")

    monkeypatch.setattr(searcher_base, "EmbeddingServerManager", manager)
    monkeypatch.setattr(api, "EmbeddingServerManager", manager)
    monkeypatch.setattr(
        api, "compute_embeddings", lambda texts, *a, **k: np.stack([_vector(t) for t in texts])
    )
    return vector_text_env


def _search_session(index_path: Path, queries: list[str]) -> list[list[str]]:
    from leann.api import LeannSearcher

    with LeannSearcher(str(index_path), enable_warmup=False, use_daemon=False) as searcher:
        return [[r.id for r in searcher.search(q, top_k=5, complexity=16)] for q in queries]


def _total_embedded(log: Path) -> int:
    total = sum(int(n) for n in log.read_text().split())
    log.unlink()
    return total


def test_a_search_session_embeds_fewer_passages_and_finds_the_same_results(
    tmp_path, searcher_servers, monkeypatch
):
    index = tmp_path / "docs.leann"
    _build(index, _random_texts(200, seed=0))
    queries = _random_texts(12, seed=1)

    monkeypatch.setenv("LEANN_HNSW_EMBEDDING_CACHE_MB", "0")
    uncached = _search_session(index, queries)
    uncached_embedded = _total_embedded(searcher_servers)
    monkeypatch.delenv("LEANN_HNSW_EMBEDDING_CACHE_MB")
    cached = _search_session(index, queries)

    assert cached == uncached
    assert _total_embedded(searcher_servers) < uncached_embedded


@pytest.mark.skipif(
    sys.platform in ("darwin", "win32"),
    reason="On macOS and Windows runners the native ``index.add()`` call that ``update_index()`` "
    "makes aborts inside the FAISS bindings, taking the whole pytest session with it.",
)
def test_an_update_through_the_cache_builds_the_same_graph_from_fewer_embeddings(
    tmp_path, searcher_servers, monkeypatch
):
    from leann.api import LeannBuilder

    base = tmp_path / "base"
    base_texts = _random_texts(120, seed=2)
    _build(base / "docs.leann", base_texts)
    added = _random_texts(8, seed=3)
    embedded = {}
    for name, bound in (("uncached", "0"), ("cached", None)):
        if bound is None:
            monkeypatch.delenv("LEANN_HNSW_EMBEDDING_CACHE_MB")
        else:
            monkeypatch.setenv("LEANN_HNSW_EMBEDDING_CACHE_MB", bound)
        shutil.copytree(base, tmp_path / name)
        updater = LeannBuilder(
            backend_name="hnsw", embedding_model="vector-text", dimensions=4, is_compact=False
        )
        for text in added:
            updater.add_text(text)
        updater.update_index(str(tmp_path / name / "docs.leann"))
        embedded[name] = _total_embedded(searcher_servers)

    graphs = [(tmp_path / name / "docs.index").read_bytes() for name in ("uncached", "cached")]
    assert graphs[0] == graphs[1]
    assert embedded["cached"] <= len(base_texts) + len(added) < embedded["uncached"]
