"""Two-level HNSW search: ``pq_bytes`` stores PQ codes at build time, ``prune_ratio`` uses them.

The faiss fork scores each step's unvisited neighbors with the PQ codes and asks the embedding
server to recompute only the most promising ones (LEANN paper, section 4.1). These tests run the
real HNSW embedding server with a model-free embedder (tests/support/vector_text_hnsw_server.py,
each passage text spells out its own vector) and count the texts it is asked to embed.
"""

import json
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
    # With the server's cache, a search embeds only what no earlier search did.
    monkeypatch.setenv("LEANN_HNSW_EMBEDDING_CACHE_MB", "0")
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


def _assert_prune_ratio_refused(searcher, reason: str) -> None:
    """``prune_ratio`` fails with the reason and both remedies, from search and from ask."""
    from leann.api import LeannChat

    chat = LeannChat("", llm_config={"type": "simulated"}, searcher=searcher)
    for call in (searcher.search, chat.ask):
        with pytest.raises(ValueError) as error:
            call(QUERY, top_k=5, prune_ratio=0.5)
        message = str(error.value)
        assert reason in message
        assert "`leann build <name> --docs <folders> --pq-bytes N --force`" in message
        assert "pq_bytes=N in LeannBuilder" in message and "set prune_ratio=0" in message


def test_prune_ratio_without_pq_codes_is_an_error(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(300, seed=2)
    index = _build(tmp_path / "plain.leann", texts)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        # At prune_ratio 0 every strategy searches as global does, with codes or without.
        assert _search(searcher, embed_log, pruning_strategy="local")[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher,
            "prune_ratio requires an index built with --pq-bytes N, and this index was built "
            "without PQ codes.",
        )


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

    texts = _corpus(300, seed=4)
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1)
    # As an update stopped between the count and its codes leaves it: the header counts
    # every passage of the graph, and the last code is missing. The fork's loader would
    # abort the process on the short read, so the codes are not loaded at all.
    _, codes_file, _ = pq_paths(tmp_path, "pq")
    with open(codes_file, "r+b") as f:
        f.truncate(codes_file.stat().st_size - (DIM + 1))
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher, "the PQ codes file pq_pq_compressed.bin of this index is incomplete"
        )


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
    meta = json.loads(Path(f"{index}.meta.json").read_text())
    assert meta.get("pq_codes", {}).get("count") == len(texts) + 2


def _update(monkeypatch, index: str, texts: list[str], **backend_kwargs) -> None:
    """``update_index`` with the model-free embedder, as ``leann build`` runs it on new files."""
    import leann.api as api
    from leann.api import LeannBuilder
    from leann.embedding_server_manager import EmbeddingServerManager

    monkeypatch.setattr(api, "compute_embeddings", lambda texts, *a, **k: _vectors(texts))
    monkeypatch.setattr(
        api,
        "EmbeddingServerManager",
        lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
    )
    updater = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        is_recompute=True,
        is_compact=False,
        **backend_kwargs,
    )
    for text in texts:
        updater.add_text(text)
    updater.update_index(index)


def _edit_meta(index: str, edit) -> None:
    meta_path = Path(f"{index}.meta.json")
    meta = json.loads(meta_path.read_text())
    edit(meta)
    meta_path.write_text(json.dumps(meta))


def _add_passages_as_0_3_9_does(monkeypatch, index: str, texts: list[str]) -> None:
    """LEANN 0.3.9 has no PQ codes: it adds passages to the graph alone and writes the metadata
    back with every key it read, the record of the codes included."""
    kept = json.loads(Path(f"{index}.meta.json").read_text())

    def forget_codes(meta):
        meta.pop("pq_codes", None)
        del meta["backend_kwargs"]["pq_bytes"]

    def restore_codes(meta):
        meta.update({key: kept[key] for key in ("pq_codes",) if key in kept})
        meta["backend_kwargs"]["pq_bytes"] = kept["backend_kwargs"]["pq_bytes"]

    _edit_meta(index, forget_codes)
    _update(monkeypatch, index, texts)
    _edit_meta(index, restore_codes)


def _use_the_codebook_of(index_dir: Path, other_dir: Path) -> None:
    from leann_backend_hnsw.pq_codes import pq_paths

    pivots, _, norm = pq_paths(index_dir, "pq")
    other_pivots, _, other_norm = pq_paths(other_dir, "pq")
    pivots.write_bytes(other_pivots.read_bytes())
    norm.write_bytes(other_norm.read_bytes())


@pytest.mark.skipif(
    sys.platform in ("darwin", "win32"),
    reason="On macOS and Windows runners the native ``index.add()`` call that ``update_index()`` "
    "makes aborts inside the FAISS bindings, taking the whole pytest session with it.",
)
@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (
            "added by 0.3.9",
            "the PQ codes of this index no longer match it: the codes file holds 300 codes, the "
            "metadata records 300, and the graph has 302 passages (passages were added without "
            "codes, for example by LEANN 0.3.9).",
        ),
        (
            "codebook of another build",
            "the PQ codebook of this index is not the one its metadata records",
        ),
        ("no record", "the metadata of this index does not record its PQ codes"),
        (
            "newer format",
            "the PQ codes of this index are in format 2, and this version of LEANN reads format 1",
        ),
    ],
)
def test_codes_that_do_not_match_the_index_turn_off_pruning_only(
    tmp_path, embed_log, monkeypatch, damage, reason
):
    from leann.api import LeannSearcher

    texts = _corpus(300, seed=6)
    index = _build(tmp_path / "pq.leann", texts, is_compact=False, pq_bytes=DIM + 1)
    if damage == "added by 0.3.9":
        added = ["4.5,-2.0,1.5,3.0", "0.1,0.1,0.1,0.1"]
        _add_passages_as_0_3_9_does(monkeypatch, index, added)
        texts = texts + added
    elif damage == "codebook of another build":
        _build(tmp_path / "other" / "pq.leann", _corpus(300, seed=7), pq_bytes=DIM + 1)
        _use_the_codebook_of(tmp_path, tmp_path / "other")
    elif damage == "no record":
        _edit_meta(index, lambda meta: meta.pop("pq_codes", None))
    else:
        _edit_meta(index, lambda meta: meta.setdefault("pq_codes", {}).update(format=2))

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher, f"prune_ratio requires PQ codes that match the index, and {reason}"
        )


@pytest.mark.parametrize("stopped", ["writing the codes", "building the graph"])
def test_a_stopped_rebuild_never_pairs_codes_with_another_codebook(
    tmp_path, embed_log, monkeypatch, stopped
):
    import leann_backend_hnsw.hnsw_backend as hnsw_backend
    import leann_backend_hnsw.pq_codes as pq_codes
    from leann.api import LeannSearcher

    old_texts, new_texts = _corpus(300, seed=8), _corpus(300, seed=9)
    index = _build(tmp_path / "pq.leann", old_texts, pq_bytes=DIM + 1)

    with monkeypatch.context() as patch:
        if stopped == "writing the codes":

            def failing_open(path, *args, **kwargs):
                if "_pq_compressed" in str(path):
                    raise OSError("disk full")
                return open(path, *args, **kwargs)

            patch.setattr(pq_codes, "open", failing_open, raising=False)
        else:
            write_pq_files = hnsw_backend.write_pq_files

            def write_then_fail(*args):
                write_pq_files(*args)
                raise OSError("stopped while building the graph")

            patch.setattr(hnsw_backend, "write_pq_files", write_then_fail)
        with pytest.raises(OSError):
            _build(tmp_path / "pq.leann", new_texts, pq_bytes=DIM + 1)

    # The new codebook is on disk beside the old graph and metadata (and the new passages, which
    # the build writes first): search still runs, and pruning is refused until a rebuild completes.
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert len(_search(searcher, embed_log)[0]) == 5
        _assert_prune_ratio_refused(
            searcher, "the PQ codebook of this index is not the one its metadata records"
        )

    # A rebuild with another size replaces the codebook and the codes together.
    _build(tmp_path / "pq.leann", new_texts, pq_bytes=3)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _exact_top(new_texts, 5)


@pytest.mark.parametrize(
    ("stored", "message"),
    [(DIM + 1, "has 5-byte PQ codes"), (None, "has no PQ codes")],
)
def test_update_with_another_pq_size_is_refused(tmp_path, embed_log, monkeypatch, stored, message):
    texts = _corpus(300, seed=10)
    build_kwargs = {"pq_bytes": stored} if stored else {}
    index = _build(tmp_path / "pq.leann", texts, is_compact=False, **build_kwargs)
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}

    with pytest.raises(ValueError, match=f"{message}.*rebuild it with --pq-bytes 3"):
        _update(monkeypatch, index, ["0.1,0.2,0.3,0.4"], pq_bytes=3)
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before
