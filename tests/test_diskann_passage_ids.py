"""A DiskANN search must return the passage that matched, whatever its ID is."""

import os
from pathlib import Path

import numpy as np
import pytest
import zmq

pytest.importorskip("leann_backend_diskann._diskannpy")

# Each passage text is its own embedding (see tests/support/vector_text_hnsw_server.py).
VECTORS = np.random.default_rng(0).standard_normal((100, 4)).round(3).astype(np.float32)
TEXTS = [",".join(str(value) for value in vector) for vector in VECTORS]


class FakeDiskIndex:
    """Exact search with the interface of the native index.

    Building and searching a real one would crash pytest where another backend has already
    loaded its own OpenMP runtime.
    """

    def batch_search(self, query, num_queries, top_k, complexity, *args):
        found = min(top_k, complexity)
        labels = np.full((1, top_k), 2**32 - 1, dtype=np.uint32)
        labels[0, :found] = np.linalg.norm(VECTORS - query, axis=1).argsort()[:found]
        return labels, np.arange(top_k, dtype=np.float32)[None]


@pytest.fixture(params=["{}", "doc-{}"], ids=["number", "name"])
def index(request, tmp_path, monkeypatch):
    """An index whose passage IDs start at 1, so none is the position of its passage."""
    from leann.api import LeannBuilder
    from leann_backend_diskann.diskann_backend import DiskannBuilder

    monkeypatch.setattr(DiskannBuilder, "build", lambda *args, **kwargs: None)
    ids = [request.param.format(i + 1) for i in range(len(TEXTS))]
    builder = LeannBuilder(
        backend_name="diskann", embedding_model="vector-text", dimensions=4, is_recompute=False
    )
    for text in TEXTS:
        builder.add_text(text)
    path = str(tmp_path / "docs.leann")
    builder.build_index_from_arrays(path, ids, VECTORS)
    return path, ids


def test_search_returns_the_matching_passages(index, monkeypatch):
    from leann.api import LeannSearcher
    from leann_backend_diskann.diskann_backend import DiskannSearcher

    def load_fake_index(self, zmq_port):
        self._index = FakeDiskIndex()

    monkeypatch.setattr(DiskannSearcher, "_ensure_index_loaded", load_fake_index)
    path, ids = index
    with LeannSearcher(path, enable_warmup=False, recompute_embeddings=False) as searcher:
        searcher.backend_impl.compute_query_embedding = lambda *args, **kwargs: VECTORS[7:8]
        # More results than the default search complexity of 64
        results = searcher.search(TEXTS[7], top_k=100)

    assert (results[0].id, results[0].text) == (ids[7], TEXTS[7])
    assert sorted((r.id, r.text) for r in results) == sorted(zip(ids, TEXTS))


def test_server_embeds_the_passage_of_a_label(index, monkeypatch):
    """A recompute search asks the embedding server for passages by label."""
    from leann.embedding_server_manager import EmbeddingServerManager
    from leann_backend_diskann import embedding_pb2

    path, _ = index
    support = str(Path(__file__).resolve().parent / "support")
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", support + (os.pathsep + existing if existing else ""))
    manager = EmbeddingServerManager("vector_text_diskann_server")
    started, port = manager.start_server(
        port=5557,
        model_name="vector-text",
        passages_file=f"{path}.meta.json",
        use_daemon=False,
    )
    assert started
    try:
        with zmq.Context() as context, context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.RCVTIMEO, 10_000)
            socket.setsockopt(zmq.LINGER, 0)
            socket.connect(f"tcp://127.0.0.1:{port}")
            request = embedding_pb2.NodeEmbeddingRequest(node_ids=[7])
            socket.send(request.SerializeToString())
            response = embedding_pb2.NodeEmbeddingResponse()
            response.ParseFromString(socket.recv())
    finally:
        manager.stop_server()

    vector = np.frombuffer(response.embeddings_data, dtype=np.float32)
    np.testing.assert_allclose(vector, VECTORS[7])
