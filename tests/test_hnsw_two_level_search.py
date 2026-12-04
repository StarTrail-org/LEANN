"""Two-level HNSW search: ``pq_bytes`` stores PQ codes at build time, ``prune_ratio`` uses them.

The faiss fork scores each step's unvisited neighbors with the PQ codes and asks the embedding
server to recompute only the most promising ones (LEANN paper, section 4.1). These tests run the
real HNSW embedding server with a model-free embedder (tests/support/vector_text_hnsw_server.py,
each passage text spells out its own vector) and count the texts it is asked to embed.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")

DIM = 4  # the support server's dimension
QUERY = "0.9,-0.4,0.3,0.6"


def _corpus(n: int, seed: int) -> list[str]:
    """Passages with norms between about 0.25 and 2, since inner-product models such as
    contriever do not normalize their embeddings."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n, DIM)) * rng.uniform(0.25, 1.0, (n, 1))
    return [",".join(f"{v:.4f}" for v in row) for row in vectors]


def _vectors(texts: list[str]) -> np.ndarray:
    return np.array([[float(v) for v in t.split(",")] for t in texts], dtype=np.float32)


def _exact_top(texts: list[str], k: int, metric: str = "mips") -> list[str]:
    vectors = _vectors(texts)
    if metric == "cosine":
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ _vectors([QUERY])[0]
    return [str(i) for i in np.argsort(-scores, kind="stable")[:k]]


@pytest.fixture
def embed_log(tmp_path, monkeypatch) -> Path:
    """Serve recompute requests with the model-free embedder; return the file that logs how
    many texts each request held."""
    from leann import searcher_base
    from leann.embedding_server_manager import EmbeddingServerManager

    support = str(Path(__file__).resolve().parent / "support")
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", support + (os.pathsep + existing if existing else ""))
    log = tmp_path / "embedded.log"
    monkeypatch.setenv("LEANN_TEST_EMBED_LOG", str(log))
    monkeypatch.setattr(
        searcher_base,
        "EmbeddingServerManager",
        lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
    )
    return log


def _build(path: Path, texts: list[str], **backend_kwargs) -> str:
    from leann.api import LeannBuilder

    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        is_recompute=True,
        num_threads=1,
        **backend_kwargs,
    )
    for text in texts:
        builder.add_text(text)
    builder.build_index_from_arrays(str(path), [str(i) for i in range(len(texts))], _vectors(texts))
    return str(path)


def _search(searcher, log: Path, **kwargs) -> tuple[list[str], int]:
    """Top-5 passage ids and the number of texts the server embedded for this search."""
    log.unlink(missing_ok=True)
    results = searcher.search(QUERY, top_k=5, complexity=32, **kwargs)
    embedded = sum(int(line) for line in log.read_text().split())
    return [r.id for r in results], embedded


@pytest.mark.parametrize("is_compact", [True, False])
@pytest.mark.parametrize("strategy", ["global", "local", "proportional"])
def test_prune_ratio_recomputes_fewer_passages_and_keeps_the_top_k(
    tmp_path, embed_log, is_compact, strategy
):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=0)
    index = _build(tmp_path / "pq.leann", texts, is_compact=is_compact, pq_bytes=DIM + 1)

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        full_ids, full_count = _search(searcher, embed_log)
        pruned_ids, pruned_count = _search(
            searcher, embed_log, prune_ratio=0.5, pruning_strategy=strategy
        )

    assert full_ids == pruned_ids == _exact_top(texts, 5)
    # This corpus recomputes 60% (global), 65% (local) and 66% (proportional) of the unpruned count.
    assert pruned_count < 0.8 * full_count


def test_prune_ratio_with_a_wider_beam(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=0)
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        ids, _ = _search(
            searcher, embed_log, prune_ratio=0.5, pruning_strategy="proportional", beam_width=4
        )
    assert ids == _exact_top(texts, 5)


def test_pq_codes_change_nothing_until_prune_ratio_is_set(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=1)
    plain = _build(tmp_path / "plain.leann", texts)
    with_pq = _build(tmp_path / "pq.leann", texts, pq_bytes=2)

    # The codes live in their own files; the graph is the same.
    assert (tmp_path / "plain.index").read_bytes() == (tmp_path / "pq.index").read_bytes()
    searches = []
    for index in (plain, with_pq):
        with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
            searches.append(_search(searcher, embed_log))
    assert searches[0] == searches[1]


def test_prune_ratio_without_pq_codes_is_an_error(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(300, seed=2)
    index = _build(tmp_path / "plain.leann", texts)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        # At prune_ratio 0 every strategy searches as global does, with codes or without.
        assert _search(searcher, embed_log, pruning_strategy="local")[0] == _exact_top(texts, 5)
        with pytest.raises(ValueError, match="--pq-bytes"):
            searcher.search(QUERY, top_k=5, prune_ratio=0.5)


@pytest.mark.parametrize(
    ("build_kwargs", "message"),
    [({"is_recompute": False}, "is_recompute"), ({"distance_metric": "l2"}, "not l2")],
)
def test_pq_bytes_is_refused_where_it_cannot_help(build_kwargs, message):
    from leann_backend_hnsw.hnsw_backend import HNSWBuilder

    with pytest.raises(ValueError, match=message):
        HNSWBuilder(pq_bytes=4, **build_kwargs)


def test_pq_bytes_is_refused_by_other_backends():
    from leann.api import LeannBuilder

    with pytest.raises(ValueError, match="hnsw backend only"):
        LeannBuilder(backend_name="ivf", embedding_model="vector-text", pq_bytes=8)


@pytest.mark.parametrize(
    ("passages", "pq_bytes", "message"),
    [
        (300, 1, "between 2 and 5"),  # no chunk left for the passage beside the norm's
        (300, DIM + 2, "between 2 and 5"),  # more chunks than the passage has dimensions
        (200, DIM + 1, "at least 256 passages"),  # fewer passages than centroids
    ],
)
def test_pq_bytes_is_refused_for_too_few_dimensions_or_passages(
    tmp_path, passages, pq_bytes, message
):
    with pytest.raises(ValueError, match=message):
        _build(tmp_path / "pq.leann", _corpus(passages, seed=5), pq_bytes=pq_bytes)


def test_a_code_file_cut_short_is_refused(tmp_path, embed_log):
    from leann.api import LeannSearcher
    from leann_backend_hnsw.pq_codes import pq_paths

    index = _build(tmp_path / "pq.leann", _corpus(300, seed=4), pq_bytes=DIM + 1)
    # As an update stopped between the count and its codes leaves it: the header counts
    # every passage of the graph, and the last code is missing.
    _, codes_file, _ = pq_paths(tmp_path, "pq")
    with open(codes_file, "r+b") as f:
        f.truncate(codes_file.stat().st_size - (DIM + 1))
    with pytest.raises(RuntimeError, match="rebuild the index"):
        LeannSearcher(index, enable_warmup=False, use_daemon=False)


@pytest.mark.skipif(
    sys.platform in ("darwin", "win32"),
    reason="On macOS and Windows runners the native ``index.add()`` call that ``update_index()`` "
    "makes aborts inside the FAISS bindings, taking the whole pytest session with it.",
)
@pytest.mark.parametrize(
    ("metric", "added", "scale"),
    [
        # Longer than every passage of the build: the best match for QUERY by inner product.
        ("mips", "4.5,-2.0,1.5,3.0", 1),
        # Short but along QUERY: the best match by cosine only.
        ("cosine", "0.09,-0.04,0.03,0.06", 2),
    ],
    ids=["mips", "cosine"],
)
def test_update_index_encodes_the_new_passages(
    tmp_path, embed_log, monkeypatch, metric, added, scale
):
    import leann.api as api
    from leann.api import LeannBuilder, LeannSearcher
    from leann.embedding_server_manager import EmbeddingServerManager
    from leann_backend_hnsw.pq_codes import pq_paths

    monkeypatch.setattr(api, "compute_embeddings", lambda texts, *a, **k: _vectors(texts))
    monkeypatch.setattr(
        api,
        "EmbeddingServerManager",
        lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
    )
    texts = _corpus(300, seed=3)
    index = _build(
        tmp_path / "pq.leann",
        texts,
        is_compact=False,
        distance_metric=metric,
        pq_bytes=DIM + 1,
    )
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _exact_top(texts, 5, metric)

    # The longest passage of the build again, scaled where the metric ignores length: in the
    # index's own space it is the same passage, so it must get the same code.
    longest = int(np.argmax(np.linalg.norm(_vectors(texts), axis=1)))
    copy = ",".join(str(scale * float(v)) for v in texts[longest].split(","))
    updater = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        is_recompute=True,
        is_compact=False,
        distance_metric=metric,
    )
    updater.add_text(added)
    updater.add_text(copy)
    updater.update_index(index)

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        results = searcher.search(QUERY, top_k=1, complexity=32, prune_ratio=0.5)
    assert [r.text for r in results] == [added]
    _, codes_file, _ = pq_paths(tmp_path, "pq")
    codes = np.frombuffer(codes_file.read_bytes()[8:], dtype=np.uint8).reshape(-1, DIM + 1)
    assert len(codes) == len(texts) + 2
    assert (codes[-1] == codes[longest]).all()
