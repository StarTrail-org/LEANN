"""HNSW indexes take removals and additions without inserting into their graph.

``LeannBuilder.update_index()`` keeps a removed passage in the graph as a node that searches route
through but never return, with the vector it stood for, and keeps an added passage beside the
graph, scored exactly at search time (the paper's soft deletion and delayed insertion). Past the
index's ``rebuild_share`` of the graph's nodes it rebuilds the graph from the passage store.
After any update a search must return what an exact search over the live passages returns: the
graphs searched here hold at most 60 nodes, and efSearch is 64, so a search visits every node it
can reach.

Every passage text spells its own embedding (``tests/support/vector_text_hnsw_server.py``), so no
model is needed: the builder embeds with the same parser, and recompute searches go through the
real HNSW embedding server.
"""

import gc
import json
import os
import pickle
from pathlib import Path

import leann.api as api
import numpy as np
import pytest
from leann.api import LeannBuilder, LeannSearcher

pytest.importorskip("leann_backend_hnsw")

from leann_backend_hnsw import faiss, hnsw_backend
from leann_backend_hnsw.hnsw_backend import HNSWBuilder, HNSWSearcher

DIM = 4
FORMS = {
    "pruned": {"is_compact": False, "is_recompute": True},
    "compact": {"is_compact": True, "is_recompute": True},
    "stored": {"is_compact": False, "is_recompute": False},
}
SHARE_VARIABLE = "LEANN_HNSW_REBUILD_SHARE"  # the share for indexes that record none
NEVER = "1000"  # a share that no update reaches


def _vector(text: str) -> list[float]:
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        return [0.0] * DIM
    return values if len(values) == DIM else [0.0] * DIM


def _text(vector) -> str:
    return ",".join(f"{v:.3f}" for v in vector)


def _corpus(n: int, seed: int, prefix: str = "p") -> dict[str, str]:
    rng = np.random.default_rng(seed)
    return {f"{prefix}{i}": _text(v) for i, v in enumerate(rng.uniform(-1, 1, (n, DIM)))}


QUERIES = list(_corpus(6, seed=99).values())


@pytest.fixture
def embedded(monkeypatch):
    """Model-free embeddings for the builder (each call's texts are recorded), for queries
    embedded in process, and for the embedding server."""
    from leann import embedding_compute, searcher_base
    from leann.embedding_server_manager import EmbeddingServerManager

    calls: list[list[str]] = []

    def embed(texts, *args, **kwargs):
        return np.array([_vector(t) for t in texts], dtype=np.float32)

    def compute_embeddings(texts, *args, **kwargs):
        calls.append(list(texts))
        return embed(texts)

    monkeypatch.setattr(api, "compute_embeddings", compute_embeddings)
    monkeypatch.setattr(embedding_compute, "compute_embeddings", embed)
    support = str(Path(__file__).resolve().parent / "support")
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", support + (os.pathsep + existing if existing else ""))
    monkeypatch.setattr(
        searcher_base,
        "EmbeddingServerManager",
        lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
    )
    monkeypatch.setenv(SHARE_VARIABLE, NEVER)
    return calls


def _builder(form: str, metric: str, **kwargs) -> LeannBuilder:
    return LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        distance_metric=metric,
        graph_degree=4,
        num_threads=1,
        is_compact=FORMS[form]["is_compact"],
        is_recompute=FORMS[form]["is_recompute"],
        **kwargs,
    )


def _build(index: Path, passages: dict[str, str], form: str, metric: str, **kwargs) -> None:
    builder = _builder(form, metric, **kwargs)
    for passage_id, text in passages.items():
        builder.add_text(text, metadata={"id": passage_id})
    builder.build_index(str(index))


def _update(index, form, metric, add=None, remove=None, **kwargs) -> None:
    builder = _builder(form, metric, **kwargs)
    for passage_id, text in (add or {}).items():
        builder.add_text(text, metadata={"id": passage_id})
    builder.update_index(str(index), remove_passage_ids=remove)


def _search(index, queries=QUERIES, top_k=5, recompute=True, **kwargs):
    with LeannSearcher(
        str(index), recompute_embeddings=recompute, enable_warmup=False, use_daemon=False
    ) as searcher:
        results = [
            [(r.id, r.score) for r in searcher.search(q, top_k=top_k, **kwargs)] for q in queries
        ]
    # Release the memory-mapped graph before the next update replaces it (Windows).
    del searcher
    gc.collect()
    return results


def _exact(live: dict[str, str], query: str, metric: str, top_k: int):
    ids = list(live)
    vectors = np.array([_vector(live[i]) for i in ids], dtype=np.float32)
    q = np.array(_vector(query), dtype=np.float32)
    if metric == "cosine":
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        q = q / np.linalg.norm(q)
    if metric == "l2":
        scores = np.square(vectors - q).sum(axis=1)
        order = np.argsort(scores, kind="stable")
    else:
        scores = vectors @ q
        order = np.argsort(-scores, kind="stable")
    return [(ids[j], float(scores[j])) for j in order[:top_k]]


def _assert_exact(results, live, metric, queries=QUERIES, top_k=5):
    for got, query in zip(results, queries, strict=True):
        want = _exact(live, query, metric, top_k)
        assert [i for i, _ in got] == [i for i, _ in want]
        assert [s for _, s in got] == pytest.approx([s for _, s in want], rel=1e-5, abs=1e-5)


def _stored_passages(index: Path) -> dict[str, str]:
    with open(f"{index}.passages.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(f"{index}.passages.idx", "rb") as f:
        offsets = pickle.load(f)
    assert sorted(offsets) == sorted(row["id"] for row in rows)
    return {row["id"]: row["text"] for row in rows}


def _side_file(index: Path) -> Path:
    return index.with_name(f"{index.name}.side.npz")


def _marker(index: Path) -> Path:
    return index.with_name(f"{index.name}.rebuilding")


def _side_counts(index: Path) -> tuple[int, int]:
    """Removed passages still in the graph, and added passages beside it."""
    if not _side_file(index).exists():
        return 0, 0
    with np.load(_side_file(index), allow_pickle=False) as side:
        return len(side["dead_labels"]), len(side["buffer_ids"])


def _edit_meta(index: Path, edit) -> None:
    meta_path = Path(f"{index}.meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    edit(meta)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def _graph_facts(passages: dict[str, str], metric: str, tmp_path: Path) -> tuple[str, list[str]]:
    """Entry point and its neighbours on every level, read from a graph that keeps its lists in
    the form the bindings expose; one build thread makes it the graph every form builds."""
    twin = tmp_path / "twin" / "twin.leann"
    vectors = np.array([_vector(t) for t in passages.values()], dtype=np.float32)
    HNSWBuilder(
        is_compact=False,
        is_recompute=False,
        distance_metric=metric,
        dimensions=DIM,
        graph_degree=4,
        num_threads=1,
    ).build(vectors, list(passages), str(twin))
    # Keep the index object alive: `.hnsw` on a temporary SWIG proxy reads freed memory.
    stored = faiss.read_index(str(twin.with_name("twin.index")))
    graph = stored.hnsw
    entry = int(graph.entry_point)
    neighbors = faiss.rev_swig_ptr(graph.neighbors.data(), int(graph.neighbors.size()))
    lo, hi = int(graph.offsets.at(entry)), int(graph.offsets.at(entry + 1))
    ids = list(passages)
    return ids[entry], sorted({ids[int(n)] for n in neighbors[lo:hi] if n >= 0} - {ids[entry]})


def _entry_point(index: Path, form: str) -> int:
    config = faiss.HNSWIndexConfig()
    config.is_compact = FORMS[form]["is_compact"]
    config.is_recompute = FORMS[form]["is_recompute"]
    stored = faiss.read_index(str(index.with_name("docs.index")), 0, config)
    return int(stored.hnsw.entry_point)


@pytest.mark.parametrize("metric", ["mips", "cosine", "l2"])
@pytest.mark.parametrize("form", list(FORMS))
def test_searches_after_updates_match_exact_search(tmp_path, embedded, form, metric):
    index = tmp_path / "docs.leann"
    live = _corpus(60, seed=1)
    _build(index, live, form, metric)
    added = _corpus(4, seed=2, prefix="new")
    removed = ["p3", "p17", "p40", "p41", "p58"]

    embedded.clear()
    _update(index, form, metric, add=added, remove=removed)
    for passage_id in removed:
        del live[passage_id]
    live.update(added)

    searches = [True, False] if form == "stored" else [True]
    for recompute in searches:
        _assert_exact(_search(index, recompute=recompute), live, metric)
        # top_k past the live count returns every live passage, in exact order.
        _assert_exact(_search(index, top_k=200, recompute=recompute), live, metric, top_k=200)

    # A pruned or compact index embeds each removed passage once, before its text goes; an
    # index that stores its vectors copies them.
    removed_texts = [_corpus(60, seed=1)[p] for p in removed] if form != "stored" else []
    assert sorted(t for call in embedded for t in call) == sorted(
        list(added.values()) + removed_texts
    )
    assert _side_counts(index) == (5, 4)
    assert _stored_passages(index) == live

    # Removing buffered passages drops them; one more graph passage becomes a dead label.
    _update(
        index,
        form,
        metric,
        add={"late": _text([0.5, -0.5, 0.25, 0.1])},
        remove=["new1", "new2", "p9"],
    )
    for passage_id in ("new1", "new2", "p9"):
        del live[passage_id]
    live["late"] = _text([0.5, -0.5, 0.25, 0.1])
    assert _side_counts(index) == (6, 3)
    assert _stored_passages(index) == live
    _assert_exact(_search(index), live, metric)


@pytest.mark.parametrize("form", list(FORMS))
def test_entry_point_and_every_neighbour_removed(tmp_path, embedded, form):
    index = tmp_path / "docs.leann"
    live = _corpus(60, seed=3)
    _build(index, live, form, "mips")
    entry, neighbours = _graph_facts(live, "mips", tmp_path)
    assert list(live)[_entry_point(index, form)] == entry
    near_entry = [live[entry]] + [_text(np.array(_vector(live[entry])) + d) for d in (0.05, -0.05)]

    _update(index, form, "mips", remove=[entry])
    del live[entry]
    _assert_exact(_search(index, queries=near_entry), live, "mips", queries=near_entry)

    # Every node the entry point links to is removed as well: searches start inside, and must
    # route through, a region where no node may be returned.
    _update(index, form, "mips", remove=neighbours)
    for passage_id in neighbours:
        del live[passage_id]
    assert _side_counts(index) == (1 + len(neighbours), 0)
    _assert_exact(_search(index, queries=near_entry), live, "mips", queries=near_entry)


@pytest.mark.parametrize("form", list(FORMS))
def test_rebuild_at_the_threshold_matches_a_fresh_build(tmp_path, embedded, form):
    index = tmp_path / "docs.leann"
    live = _corpus(60, seed=4)
    _build(index, live, form, "cosine", rebuild_share=0.1)

    # 3 of 60 nodes (5 %) stay beside the graph.
    live["a0"] = _text([1, 0.2, 0, 0])
    _update(index, form, "cosine", add={"a0": live["a0"]}, remove=["p1", "p2"])
    assert _side_counts(index) == (2, 1)

    # 7 of 60 (11.7 %) pass the threshold: the graph is rebuilt from the live passages.
    added = {"a1": _text([0, 1, 0.3, 0]), "a2": _text([0.1, 0.1, 1, 0])}
    embedded.clear()
    _update(index, form, "cosine", add=added, remove=["p5", "p6"])
    for passage_id in ("p1", "p2", "p5", "p6"):
        del live[passage_id]
    live.update(added)

    embedded_texts = sorted(t for call in embedded for t in call)
    if form == "stored":
        # Removed and kept graph passages come from the index's own storage.
        assert embedded_texts == sorted(added.values())
    else:
        # p5 and p6 once before their text goes, then the 56 graph passages that stay.
        assert len(embedded_texts) == len(added) + 2 + 56
    assert not _side_file(index).exists()
    assert not _marker(index).exists()
    assert not (tmp_path / ".docs.leann.rebuild").exists()
    ids = (tmp_path / "docs.ids.txt").read_text(encoding="utf-8").splitlines()
    assert sorted(ids) == sorted(live)
    assert _stored_passages(index) == live
    meta = json.loads((tmp_path / "docs.leann.meta.json").read_text(encoding="utf-8"))
    assert (meta["is_compact"], meta["is_pruned"]) == (
        FORMS[form]["is_compact"],
        FORMS[form]["is_recompute"],
    )

    fresh = tmp_path / "fresh" / "docs.leann"
    _build(fresh, live, form, "cosine")
    rebuilt, fresh_results = _search(index), _search(fresh)
    for got, want in zip(rebuilt, fresh_results, strict=True):
        assert [i for i, _ in got] == [i for i, _ in want]
        assert [s for _, s in got] == pytest.approx([s for _, s in want], rel=1e-5, abs=1e-5)
    _assert_exact(rebuilt, live, "cosine")


def test_the_threshold_is_a_share_of_graph_labels_that_must_be_passed(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    live = _corpus(60, seed=16)
    _build(index, live, "pruned", "mips", rebuild_share=0.1)

    # 3 removed and 3 added are 6 of the graph's 60 labels (dead ones included): 10 % is not
    # past the threshold, though it is 6 of the 57 live passages left in the graph.
    added = {f"a{i}": _text([0.3 * i, 1, -0.2, 0.5]) for i in range(3)}
    _update(index, "pruned", "mips", add=added, remove=["p1", "p2", "p3"])
    assert _side_counts(index) == (3, 3)

    # The seventh passes it.
    added["a3"] = _text([1, -0.4, 0.2, 0.1])
    _update(index, "pruned", "mips", add={"a3": added["a3"]})
    assert not _side_file(index).exists()
    for passage_id in ("p1", "p2", "p3"):
        del live[passage_id]
    live.update(added)
    assert _stored_passages(index) == live
    _assert_exact(_search(index), live, "mips")


def _recorded_share(index: Path):
    meta = json.loads(Path(f"{index}.meta.json").read_text(encoding="utf-8"))
    return meta["backend_kwargs"].get("rebuild_share", "none recorded")


@pytest.mark.parametrize("variable", ["0", NEVER])
def test_indexes_in_one_process_keep_their_own_shares(tmp_path, embedded, monkeypatch, variable):
    monkeypatch.setenv(SHARE_VARIABLE, variable)
    low, high = tmp_path / "low" / "docs.leann", tmp_path / "high" / "docs.leann"
    _build(low, _corpus(20, seed=28), "pruned", "mips", rebuild_share=0.1)
    _build(high, _corpus(20, seed=28), "pruned", "mips", rebuild_share=0.5)

    # The updating builders get no share. 2 of 20 nodes are 0.1 and do not pass it; 3 do.
    for index in (low, high):
        _update(index, "pruned", "mips", remove=["p1", "p2"])
        assert _side_counts(index) == (2, 0)
        _update(index, "pruned", "mips", remove=["p3"])
    assert (_side_counts(low), _side_counts(high)) == ((0, 0), (3, 0))
    assert (_recorded_share(low), _recorded_share(high)) == (0.1, 0.5)


def test_a_share_given_to_an_update_replaces_the_recorded_one(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    _build(index, _corpus(20, seed=29), "pruned", "mips", rebuild_share=0.1)

    def backend_kwargs():
        return json.loads(Path(f"{index}.meta.json").read_text(encoding="utf-8"))["backend_kwargs"]

    built = backend_kwargs()
    # It decides this update (0.1 would rebuild for 3 of 20) and, once recorded, the next.
    _update(index, "pruned", "mips", remove=["p1", "p2", "p3"], rebuild_share=0.5)
    assert _side_counts(index) == (3, 0)
    assert backend_kwargs() == built | {"rebuild_share": 0.5}
    _update(index, "pruned", "mips", remove=["p4"])
    assert _side_counts(index) == (4, 0)

    # 5 of 20 pass 0.2. The new share outlives the graph it was given for.
    _update(index, "pruned", "mips", remove=["p5"], rebuild_share=0.2)
    assert _side_counts(index) == (0, 0)
    assert backend_kwargs() == built | {"rebuild_share": 0.2}
    _update(index, "pruned", "mips", remove=["p6", "p7", "p8"])
    assert _side_counts(index) == (3, 0)  # 3 of 15 are 0.2
    _update(index, "pruned", "mips", remove=["p9"])
    assert _side_counts(index) == (0, 0)
    assert backend_kwargs() == built | {"rebuild_share": 0.2}


def test_the_write_that_commits_an_update_records_its_share(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    _build(index, _corpus(20, seed=30), "pruned", "mips", rebuild_share=0.1)

    def recorded_after_a_stop(owner, name):
        real = getattr(owner, name)

        def stop(*args):
            real(*args)
            raise RuntimeError(f"stopped after {name}")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(owner, name, staticmethod(stop) if owner is LeannBuilder else stop)
            with pytest.raises(RuntimeError, match="stopped after"):
                _update(index, "pruned", "mips", remove=["p1"], rebuild_share=0.5)
        return _recorded_share(index)

    # An update that repairs an interrupted rebuild writes the metadata for the repair as well.
    _marker(index).touch()
    with pytest.raises(ValueError, match="already exists"):
        _update(index, "pruned", "mips", add={"p2": _text([1, 0, 0, 0])}, rebuild_share=0.5)
    assert not _marker(index).exists()
    assert _recorded_share(index) == 0.1

    assert recorded_after_a_stop(hnsw_backend, "stage_side_state") == 0.1
    assert _side_counts(index) == (0, 0)
    assert recorded_after_a_stop(LeannBuilder, "_write_meta") == 0.5
    assert json.loads(Path(f"{index}.meta.json").read_text())["side_state"]["dead"] == 1


@pytest.mark.parametrize(("variable", "passages"), [("0.1", 50), (None, 100), ("", 100)])
def test_the_variable_is_the_default_of_indexes_that_record_no_share(
    tmp_path, embedded, monkeypatch, variable, passages
):
    if variable is None:
        monkeypatch.delenv(SHARE_VARIABLE)
    else:
        monkeypatch.setenv(SHARE_VARIABLE, variable)
    index = tmp_path / "docs.leann"
    _build(index, _corpus(passages, seed=31), "pruned", "mips", rebuild_share=None)
    # Without the variable the default is 0.05. Both make 5 passages the most that stay.
    _update(index, "pruned", "mips", remove=["p1", "p2", "p3", "p4", "p5"])
    assert _side_counts(index) == (5, 0)
    _update(index, "pruned", "mips", remove=["p6"])
    assert _side_counts(index) == (0, 0)
    assert _recorded_share(index) == "none recorded"


@pytest.mark.parametrize(("share", "side"), [(0, (0, 0)), (1.5, (12, 0))])
def test_a_share_may_be_zero_or_above_one(tmp_path, embedded, share, side):
    index = tmp_path / "docs.leann"
    _build(index, _corpus(20, seed=32), "pruned", "mips", rebuild_share=share)
    _update(index, "pruned", "mips", remove=["p1"] if share == 0 else [f"p{i}" for i in range(12)])
    assert _side_counts(index) == side


@pytest.mark.parametrize("share", [-0.1, float("nan"), float("inf"), "0.1", True])
def test_a_share_that_is_no_number_from_zero_up_is_refused(embedded, share):
    with pytest.raises(ValueError, match="^rebuild_share must be a finite number, 0 or more, not "):
        _builder("pruned", "mips", rebuild_share=share)


@pytest.mark.parametrize("variable", ["-1", "nan", "inf", "5%"])
def test_a_variable_that_is_no_number_from_zero_up_is_refused(
    tmp_path, embedded, monkeypatch, variable
):
    index = tmp_path / "docs.leann"
    _build(index, _corpus(20, seed=33), "pruned", "mips")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setenv(SHARE_VARIABLE, variable)
    with pytest.raises(ValueError, match=f"^{SHARE_VARIABLE} must be a finite number"):
        _update(index, "pruned", "mips", remove=["p1"])
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("share", [0, 0.1])
def test_other_backends_refuse_a_share(share):
    with pytest.raises(ValueError) as error:
        LeannBuilder(backend_name="ivf", rebuild_share=share)
    assert str(error.value) == "rebuild_share applies to the hnsw backend only, not ivf."


def test_a_side_file_naming_labels_the_graph_lacks_is_refused(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    _build(index, _corpus(20, seed=17), "pruned", "mips")
    no_vectors = np.zeros((0, DIM), dtype=np.float32)
    record = hnsw_backend.stage_side_state(
        index,
        hnsw_backend.SideState(
            np.array([20], dtype=np.int64),
            np.zeros((1, DIM), dtype=np.float32),
            np.zeros(0, dtype=str),
            no_vectors,
        ),
        graph_labels=20,
    )
    _edit_meta(index, lambda meta: meta.update(side_state=record))
    hnsw_backend.publish_side_state(index)
    with pytest.raises(RuntimeError, match="does not have"):
        LeannSearcher(str(index), enable_warmup=False, use_daemon=False)
    with pytest.raises(RuntimeError, match="does not have"):
        _update(index, "pruned", "mips", add={"new": _text([0.1, 0.2, 0.3, 0.4])})


def test_a_full_build_drops_the_side_state_of_the_graph_it_replaces(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    passages = _corpus(30, seed=18)
    _build(index, passages, "pruned", "l2")
    _update(index, "pruned", "l2", remove=["p3"])
    assert _side_counts(index) == (1, 0)

    # The same passages built again at the same path: label 3 is p3 again, and live.
    _build(index, passages, "pruned", "l2")
    assert not _side_file(index).exists()
    assert _stored_passages(index) == passages
    queries = [passages["p3"], *QUERIES]
    _assert_exact(_search(index, queries=queries), passages, "l2", queries=queries)


def test_repeated_edits_of_one_passage_keep_the_side_state_small(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    live = _corpus(40, seed=5)
    _build(index, live, "pruned", "mips")
    current = "p7"
    for edit in range(5):
        new_id = f"p7-v{edit}"
        text = _text([0.2 * edit, 1, -0.5, 0.3])
        _update(index, "pruned", "mips", add={new_id: text}, remove=[current])
        del live[current]
        live[new_id] = text
        current = new_id
        # p7's node stays dead; each version replaces the previous one in the buffer.
        assert _side_counts(index) == (1, 1)
    assert _stored_passages(index) == live
    _assert_exact(_search(index), live, "mips")


@pytest.mark.parametrize("scheme", ["sequential", "content-hash"])
def test_remove_readd_remove_keeps_ids_apart(tmp_path, embedded, scheme):
    index = tmp_path / "docs.leann"
    texts = list(_corpus(30, seed=6).values())
    options = {"passage_id_scheme": scheme}
    builder = _builder("pruned", "mips", **options)
    for text in texts:
        builder.add_text(text)
    builder.build_index(str(index))
    live = _stored_passages(index)
    target_id = next(i for i, t in live.items() if t == texts[4])

    def readd():
        builder = _builder("pruned", "mips", **options)
        builder.add_text(texts[4])
        builder.update_index(str(index))
        return next(i for i, t in _stored_passages(index).items() if t == texts[4])

    _update(index, "pruned", "mips", remove=[target_id], **options)
    del live[target_id]
    readded_id = readd()
    if scheme == "content-hash":
        # The content's ID again: the dead node keeps it, the buffer holds the passage.
        assert readded_id == target_id
    else:
        # Never an ID that a line of ids.txt holds, dead or alive.
        assert readded_id == str(len(texts))
    live[readded_id] = texts[4]
    assert _side_counts(index) == (1, 1)
    results = _search(index, queries=[texts[4], *QUERIES])
    assert [i for i, _ in results[0]].count(readded_id) == 1
    _assert_exact(results, live, "mips", queries=[texts[4], *QUERIES])

    _update(index, "pruned", "mips", remove=[readded_id], **options)
    del live[readded_id]
    assert _side_counts(index) == (1, 0)
    assert texts[4] not in _stored_passages(index).values()
    _assert_exact(_search(index, queries=[texts[4]]), live, "mips", queries=[texts[4]])


def _grep(index: Path, text: str) -> list[tuple[str, str]]:
    with LeannSearcher(str(index), enable_warmup=False, use_daemon=False) as searcher:
        results = [(r.id, r.metadata["version"]) for r in searcher.search(text, use_grep=True)]
    del searcher
    gc.collect()
    return results


@pytest.mark.parametrize("scheme", ["sequential", "content-hash"])
def test_grep_search_reads_no_removed_or_replaced_line(tmp_path, embedded, scheme):
    """Grep search reads every line of the passage file, so an update must leave no line that
    the offset map does not point to."""
    index = tmp_path / "docs.leann"
    options = {"passage_id_scheme": scheme}

    def update(add, remove=None):
        builder = _builder("pruned", "mips", **options)
        for text, version in add:
            builder.add_text(text, metadata={"version": version})
        builder.update_index(str(index), remove_passage_ids=remove)

    builder = _builder("pruned", "mips", **options)
    for text in _corpus(30, seed=13).values():
        builder.add_text(text, metadata={"version": "built"})
    builder.build_index(str(index))
    first = _text([0.3, -0.6, 0.9, 0.1])
    update([(first, "added")])
    first_id = next(i for i, t in _stored_passages(index).items() if t == first)

    if scheme == "content-hash":
        # Removed and added again in one update: the passage keeps its content's ID.
        update([(first, "re-added")], remove=[first_id])
        assert _grep(index, first) == [(first_id, "re-added")]
    else:
        second = _text([-0.4, 0.2, 0.5, 0.8])
        update([(second, "replacement")], remove=[first_id])
        assert _grep(index, first) == []
        assert [version for _, version in _grep(index, second)] == ["replacement"]
    _stored_passages(index)  # one line per offset


def test_an_update_stopped_after_its_append_keeps_each_passage_its_text(tmp_path, embedded):
    """Until the side state is committed a search sees the old index, so an ID the update
    assigns must not be one whose text the passage store still serves."""
    index = tmp_path / "docs.leann"
    texts = list(_corpus(30, seed=15).values())
    builder = _builder("pruned", "mips")
    for text in texts:
        builder.add_text(text)
    builder.build_index(str(index))
    first, second = _text([0.3, -0.6, 0.9, 0.1]), _text([-0.4, 0.2, 0.5, 0.8])
    builder = _builder("pruned", "mips")
    builder.add_text(first)
    builder.update_index(str(index))

    real_append = LeannBuilder._append_passages

    def append_then_stop(*args):
        real_append(*args)
        raise RuntimeError("stopped after the append")

    builder = _builder("pruned", "mips")
    builder.add_text(second)
    with pytest.MonkeyPatch.context() as stop:
        stop.setattr(LeannBuilder, "_append_passages", staticmethod(append_then_stop))
        with pytest.raises(RuntimeError, match="stopped"):
            builder.update_index(str(index), remove_passage_ids=[str(len(texts))])

    with LeannSearcher(str(index), enable_warmup=False, use_daemon=False) as searcher:
        found = searcher.search(first, top_k=1)[0]
    del searcher
    gc.collect()
    assert (found.id, found.text) == (str(len(texts)), first)


def test_migrate_ids_refuses_an_index_with_updates_beside_its_graph(
    tmp_path, embedded, monkeypatch, capsys
):
    from types import SimpleNamespace

    from leann.cli import LeannCLI

    monkeypatch.chdir(tmp_path)
    index = tmp_path / ".leann" / "indexes" / "docs" / "documents.leann"
    _build(index, _corpus(20, seed=14), "pruned", "mips")
    _update(index, "pruned", "mips", add={"new": _text([0.1, 0.9, 0.2, 0.3])}, remove=["p4"])
    files = sorted(index.parent.iterdir())
    before = {path: path.read_bytes() for path in files}

    LeannCLI().migrate_ids(SimpleNamespace(index_name="docs", dry_run=False, yes=True))

    # ids.txt lists graph labels, which no longer follow the lines of passages.jsonl.
    assert "Cannot migrate 'docs'" in capsys.readouterr().out
    assert {path: path.read_bytes() for path in sorted(index.parent.iterdir())} == before


def test_metadata_filters_widen_over_removed_and_added_passages(tmp_path, embedded):
    index = tmp_path / "docs.leann"
    passages = _corpus(50, seed=7)
    builder = _builder("pruned", "mips")
    for n, (passage_id, text) in enumerate(passages.items()):
        builder.add_text(text, metadata={"id": passage_id, "group": "b" if n % 10 == 0 else "a"})
    builder.build_index(str(index))
    added = {"b-new": _text([-0.9, -0.8, 0.1, 0.0])}
    builder = _builder("pruned", "mips")
    builder.add_text(added["b-new"], metadata={"id": "b-new", "group": "b"})
    builder.update_index(str(index), remove_passage_ids=["p10", "p20"])

    live_b = {pid: t for n, (pid, t) in enumerate(passages.items()) if n % 10 == 0}
    del live_b["p10"], live_b["p20"]
    live_b.update(added)
    results = _search(index, top_k=3, metadata_filters={"group": {"==": "b"}})
    _assert_exact(results, live_b, "mips", top_k=3)


@pytest.mark.parametrize("metric", ["mips", "cosine", "l2"])
def test_several_queries_in_one_call(tmp_path, embedded, metric):
    index = tmp_path / "docs.leann"
    live = _corpus(50, seed=8)
    _build(index, live, "stored", metric)
    added = _corpus(3, seed=9, prefix="new")
    _update(index, "stored", metric, add=added, remove=["p0", "p11", "p12"])
    for passage_id in ("p0", "p11", "p12"):
        del live[passage_id]
    live.update(added)

    searcher = HNSWSearcher(str(index), enable_warmup=False, use_daemon=False)
    queries = np.array([_vector(q) for q in QUERIES], dtype=np.float32)
    result = searcher.search(queries, top_k=5, recompute_embeddings=False)
    del searcher
    gc.collect()
    got = [
        list(zip(labels, scores.tolist()))
        for labels, scores in zip(result["labels"], result["distances"])
    ]
    _assert_exact(got, live, metric)


@pytest.mark.parametrize(
    "crash_after",
    [
        "append",
        "staged side state",
        "commit",
        "bm25",
        "passage store swap",
        "compaction",
        "metadata",
        "graph swap",
    ],
)
def test_an_update_stopped_after_each_step(tmp_path, embedded, monkeypatch, crash_after):
    """What a search sees after the update stops at each step, and what the next update does."""
    index = tmp_path / "docs.leann"
    old = _corpus(40, seed=10)
    _build(index, old, "pruned", "mips")
    added = {"new0": _text([0.9, 0.9, -0.2, 0.1]), "new1": _text([-0.3, 0.8, 0.8, 0.0])}
    removed = ["p2", "p30"]
    new = {k: v for k, v in old.items() if k not in removed} | added

    class CrashError(Exception):
        pass

    crash = pytest.MonkeyPatch()

    def after(owner, name):
        real = getattr(owner, name)

        def stop(*args, **kwargs):
            real(*args, **kwargs)
            raise CrashError(name)

        crash.setattr(owner, name, staticmethod(stop) if owner is LeannBuilder else stop)

    if crash_after == "append":
        after(LeannBuilder, "_append_passages")
    elif crash_after == "staged side state":
        after(hnsw_backend, "stage_side_state")
    elif crash_after == "commit":
        after(LeannBuilder, "_write_meta")
    elif crash_after == "passage store swap":
        # Between the compacted passage file and its offsets, the two files that change together.
        real_write = api.write_offset_map

        def write_offset_map(path, offsets):
            if _marker(index).exists():
                raise CrashError("between the passage file and its offsets")
            real_write(path, offsets)

        crash.setattr(api, "write_offset_map", write_offset_map)
    elif crash_after == "bm25":
        after(LeannBuilder, "_update_bm25")
    elif crash_after == "compaction":
        after(LeannBuilder, "_compact_passages")
    else:
        # The two last steps happen only when the update rebuilds the graph.
        crash.setenv(SHARE_VARIABLE, "0.05")
        real_swap = hnsw_backend.swap_in_graph

        def swap(index_path, staging_dir, write_meta):
            if crash_after == "metadata":
                raise CrashError("before the swap")

            class StopAfterGraph:
                replaced = 0

                def __getattr__(self, name):
                    return getattr(os, name)

                def replace(self, src, dst):
                    if self.replaced:
                        raise CrashError("after the graph was replaced")
                    self.replaced += 1
                    os.replace(src, dst)

            crash.setattr(hnsw_backend, "os", StopAfterGraph())
            try:
                real_swap(index_path, staging_dir, write_meta)
            finally:
                crash.setattr(hnsw_backend, "os", os)

        crash.setattr(hnsw_backend, "swap_in_graph", swap)

    try:
        with pytest.raises(CrashError):
            _update(index, "pruned", "mips", add=added, remove=removed)
    finally:
        crash.undo()

    if crash_after in ("append", "staged side state"):
        # Nothing committed: the old index, with the appended passages unreferenced.
        _assert_exact(_search(index), old, "mips")
        _update(index, "pruned", "mips", add=added, remove=removed)
    elif crash_after in ("graph swap", "passage store swap"):
        with pytest.raises(RuntimeError, match="update_index"):
            LeannSearcher(str(index), enable_warmup=False, use_daemon=False)
        # With nothing to change, the next update rebuilds the graph from the passage store.
        _builder("pruned", "mips").update_index(str(index))
        assert not _marker(index).exists()
        assert not _side_file(index).exists()
    else:
        # Committed: searches see the update; the next update finishes what was left.
        _assert_exact(_search(index), new, "mips")
        if crash_after in ("commit", "bm25"):
            assert old["p2"] in _stored_passages(index).values()  # compaction not yet run
        _update(index, "pruned", "mips", add={"later": _text([0, 0, 1, 1])})
        new["later"] = _text([0, 0, 1, 1])
    assert _stored_passages(index) == new
    _assert_exact(_search(index), new, "mips")


@pytest.mark.parametrize(
    ("scenario", "error", "message"),
    [
        ("provider fails", TimeoutError, "provider timed out"),
        ("other dimension", ValueError, "Dimension mismatch"),
        ("vector missing", ValueError, "2 vectors for 3 passages"),
        ("removed passage's vector missing", ValueError, "1 vectors for 2 passages"),
        ("live ID", ValueError, "'p5' already exists"),
        ("ID used twice", ValueError, "'p2' is used by multiple"),
    ],
)
def test_a_failed_update_leaves_the_index_as_it_was(
    tmp_path, embedded, monkeypatch, scenario, error, message
):
    """The removals wait for the new passages, as they do for IVF (#579)."""
    index = tmp_path / "docs.leann"
    _build(index, _corpus(30, seed=27), "pruned", "mips", rebuild_share=0.1)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    embed = api.compute_embeddings

    def compute_embeddings(texts, *args, **kwargs):
        vectors = embed(texts, *args, **kwargs)
        if scenario == "provider fails":
            raise TimeoutError("provider timed out")
        if scenario == "other dimension":
            return np.ones((len(texts), DIM + 1), dtype=np.float32)
        # The new passages are embedded first, then the removed ones.
        short = {"vector missing": 1, "removed passage's vector missing": 2}.get(scenario)
        return vectors[:-1] if short == len(embedded) else vectors

    monkeypatch.setattr(api, "compute_embeddings", compute_embeddings)
    ids = {"live ID": ["p2", "p5"], "ID used twice": ["p2", "p2"]}.get(scenario, ["p2", "a", "b"])
    builder = _builder("pruned", "mips", rebuild_share=0.5)
    for n, passage_id in enumerate(ids):
        builder.add_text(_text([0.1 * n, 0.9, -0.3, 0.4]), metadata={"id": passage_id})
    embedded.clear()
    with pytest.raises(error, match=message):
        builder.update_index(str(index), remove_passage_ids=["p2", "p3"])
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_server_answers_removed_nodes_from_their_stored_vectors(tmp_path, embedded):
    from leann.embedding_server_manager import EmbeddingServerManager
    from leann.searcher_base import ReusableZMQConnection

    index = tmp_path / "docs.leann"
    passages = _corpus(20, seed=11)
    _build(index, passages, "pruned", "l2")
    # Removed out of label order, and beside a side state that already holds dead labels.
    _update(index, "pruned", "l2", remove=["p9", "p5"])
    _update(index, "pruned", "l2", remove=["p2"])
    for passage_id in ("p2", "p5", "p9"):
        assert passages[passage_id] not in _stored_passages(index).values()

    manager = EmbeddingServerManager("vector_text_hnsw_server")
    started, port = manager.start_server(
        port=5557,
        model_name="vector-text",
        passages_file=str(tmp_path / "docs.leann.meta.json"),
        distance_metric="l2",
        use_daemon=False,
        enable_warmup=False,
    )
    assert started
    connection = ReusableZMQConnection()
    try:
        connection.connect(port)
        query = [0.1, 0.2, 0.3, 0.4]
        distances = connection.send_recv([[2, 5, 9, 6], query])[0]
        dims, flat = connection.send_recv([[9, 2]])
    finally:
        connection.close()
        manager.stop_server()
    vectors = {i: np.array(_vector(passages[f"p{i}"])) for i in (2, 5, 6, 9)}
    expected = [np.square(vectors[i] - query).sum() for i in (2, 5, 9, 6)]
    assert distances == pytest.approx(expected, rel=1e-5)
    assert dims == [2, DIM]
    assert flat == pytest.approx(vectors[9].tolist() + vectors[2].tolist(), rel=1e-5)


def _cli_index(tmp_path, monkeypatch, files: dict[str, str], *options: str):
    """`leann build docs --docs <tmp_path>/docs <options>` over one text file per passage, run in
    process; returns the command without the options."""
    import asyncio

    from leann.cli import LeannCLI

    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    for name, text in files.items():
        (docs / f"{name}.txt").write_text(text, encoding="utf-8")

    def load_documents(paths, _file_types, include_hidden=False, args=None):
        found = []
        for path in map(Path, paths):
            for file in sorted(path.glob("*.txt")) if path.is_dir() else [path]:
                if file.exists():
                    found.append(
                        {
                            "text": file.read_text(encoding="utf-8"),
                            "metadata": {"file_path": str(file.resolve())},
                        }
                    )
        return found

    cli = LeannCLI()
    monkeypatch.setattr(cli, "load_documents", load_documents)
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    build = ["build", "docs", "--docs", str(docs), "--backend-name", "hnsw"]
    asyncio.run(cli.build_index(cli.create_parser().parse_args([*build, *options])))
    return cli, build, docs


def _assert_files_are_searched_exactly(index: Path, docs: Path) -> None:
    current = {p.stem: p.read_text(encoding="utf-8") for p in docs.glob("*.txt")}
    assert sorted(_stored_passages(index).values()) == sorted(current.values())
    text_of = _stored_passages(index)
    for got, query in zip(_search(index), QUERIES):
        want = _exact(current, query, "mips", 5)
        assert [text_of[i] for i, _ in got] == [current[name] for name, _ in want]


def test_cli_updates_a_modified_a_removed_and_an_added_file(tmp_path, embedded, monkeypatch):
    import asyncio

    cli, build, docs = _cli_index(tmp_path, monkeypatch, _corpus(12, seed=12, prefix="f"))

    (docs / "f1.txt").write_text(_text([0.7, -0.7, 0.1, 0.0]), encoding="utf-8")
    (docs / "f2.txt").unlink()
    (docs / "f99.txt").write_text(_text([-0.2, 0.4, 0.9, 0.5]), encoding="utf-8")
    asyncio.run(cli.build_index(cli.create_parser().parse_args(build)))

    index = Path(cli.get_index_path("docs"))
    assert _side_counts(index) == (2, 2)  # f1's and f2's old chunks; f1's and f99's new ones
    _assert_files_are_searched_exactly(index, docs)

    # Deleting every file still drops the index through the full rebuild (#491).
    for file in docs.glob("*.txt"):
        file.unlink()
    asyncio.run(cli.build_index(cli.create_parser().parse_args(build)))
    assert not Path(f"{index}.meta.json").exists()
    assert not _side_file(index).exists()


def test_the_cli_replays_the_share_that_the_index_records(tmp_path, embedded, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    # An update that lost the index's share would rebuild the graph and empty the side state.
    monkeypatch.setenv(SHARE_VARIABLE, "0")
    cli, build, docs = _cli_index(
        tmp_path, monkeypatch, _corpus(12, seed=34, prefix="f"), "--rebuild-share", "0.5"
    )
    index = Path(cli.get_index_path("docs"))

    def edit_then(name: str, command) -> tuple[int, int]:
        (docs / f"{name}.txt").write_text(_text([0.7, -0.7, 0.1, int(name[1:])]), encoding="utf-8")
        asyncio.run(command)
        return _side_counts(index)

    def leann_build(*options):
        return cli.build_index(cli.create_parser().parse_args([*build, *options]))

    def leann_rebuild(force=False):
        return cli.rebuild_index(SimpleNamespace(index_name="docs", force=force))

    assert _recorded_share(index) == 0.5
    assert edit_then("f1", leann_build()) == (1, 1)
    assert edit_then("f2", leann_rebuild()) == (2, 2)
    assert edit_then("f3", cli._watch_trigger_build("docs")) == (3, 3)
    assert _recorded_share(index) == 0.5
    # A share given to a later build replaces it, also for a full rebuild after a build without one.
    assert edit_then("f4", leann_build("--rebuild-share", "2")) == (4, 4)
    assert edit_then("f5", leann_build()) == (5, 5)
    assert edit_then("f6", leann_rebuild(force=True)) == (0, 0)
    assert _recorded_share(index) == 2
    assert edit_then("f7", cli._watch_trigger_build("docs")) == (1, 1)


@pytest.mark.parametrize("change", ["modified", "removed"])
def test_a_forced_rebuild_keeps_the_graph_format_that_updates_kept(
    tmp_path, embedded, monkeypatch, change
):
    import asyncio
    from types import SimpleNamespace

    files = _corpus(12, seed=35, prefix="f")
    cli, build, docs = _cli_index(tmp_path, monkeypatch, files, "--compact")
    index = Path(cli.get_index_path("docs"))

    def compact_after(*options, edit=None) -> bool:
        """Build with these options, or rebuild by name when there are none."""
        if edit and change == "modified":
            (docs / f"{edit}.txt").write_text(_text([0.7, -0.7, 0.1, 0.2]), encoding="utf-8")
        elif edit:
            (docs / f"{edit}.txt").unlink()
        if options:
            asyncio.run(cli.build_index(cli.create_parser().parse_args(options)))
        else:
            asyncio.run(cli.rebuild_index(SimpleNamespace(index_name="docs", force=True)))
        return json.loads(Path(f"{index}.meta.json").read_text(encoding="utf-8"))["is_compact"]

    assert compact_after(*build, edit="f1")
    assert _side_counts(index)[0] == 1  # an update, which keeps the graph
    assert compact_after()
    # A full build records what its own command says, and an update an explicit --compact.
    assert not compact_after(*build, "--force")
    assert not compact_after()
    assert not compact_after(*build, "--compact", edit="f2")
    assert _side_counts(index)[0] == 1
    assert compact_after()


def test_the_build_command_describes_and_forwards_the_share(capsys):
    from leann.cli import LeannCLI

    parser = LeannCLI().create_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["build", "--help"])
    described = " ".join(capsys.readouterr().out.split())
    option = described[described.index("--rebuild-share R HNSW only: ") :]
    assert "default: 0.05" in option[: option.index("--compact")]

    build = ["build", "docs", "--docs", "."]
    given = parser.parse_args([*build, "--rebuild-share", "0"])
    assert LeannCLI._backend_build_options(given) == {"rebuild_share": 0.0}
    assert LeannCLI._backend_build_options(parser.parse_args(build)) == {}


def test_the_metadata_records_the_side_state_it_commits(tmp_path, embedded):
    import hashlib

    index = tmp_path / "docs.leann"
    passages = _corpus(30, seed=21)
    _build(index, passages, "pruned", "mips")
    # Without updates, the index is as `main` writes it: no record, no side file.
    assert "side_state" not in json.loads(Path(f"{index}.meta.json").read_text())
    assert not _side_file(index).exists()

    _update(index, "pruned", "mips", add={"new": _text([0.4, 0.1, -0.2, 0.9])}, remove=["p3"])
    meta = json.loads(Path(f"{index}.meta.json").read_text())
    assert meta.get("side_state") == {
        "dead": 1,
        "buffered": 1,
        "graph_labels": 30,
        "sha256": hashlib.sha256(_side_file(index).read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize("damage", ["missing", "another state", "unrecorded", "graph changed"])
def test_side_state_that_does_not_match_the_metadata_is_refused(tmp_path, embedded, damage):
    """A reader that ignored the side state would return removed passages and miss added ones."""
    index = tmp_path / "docs.leann"
    _build(index, _corpus(30, seed=22), "pruned", "mips")
    _update(index, "pruned", "mips", add={"a": _text([0.4, 0.1, -0.2, 0.9])}, remove=["p3"])
    first = _side_file(index).read_bytes()
    _update(index, "pruned", "mips", add={"b": _text([-0.4, 0.3, 0.2, 0.1])}, remove=["p8"])
    if damage == "missing":
        _side_file(index).unlink()
    elif damage == "another state":
        _side_file(index).write_bytes(first)
    elif damage == "unrecorded":
        # As LEANN 0.3.9's LeannBuilder.build_index leaves it: its metadata beside the old side file.
        _edit_meta(index, lambda meta: meta.pop("side_state", None))
    else:
        # As LEANN 0.3.9 leaves it after inserting a passage: one more label, the record unchanged.
        _edit_meta(index, lambda meta: meta.setdefault("side_state", {}).update(graph_labels=31))

    for open_index in (
        lambda: LeannSearcher(str(index), enable_warmup=False, use_daemon=False),
        lambda: _update(index, "pruned", "mips", add={"c": _text([0.1, 0.1, 0.1, 0.1])}),
    ):
        with pytest.raises(RuntimeError, match=r"Build the index again \(LeannBuilder.build_index"):
            open_index()


class _CutShort:
    """A file whose first write stores half its data and fails, as a crash in the middle of the
    write leaves it."""

    def __init__(self, file):
        self._file = file

    def write(self, data):
        self._file.write(data[: len(data) // 2])
        self._file.flush()
        raise OSError("stopped in the middle of the write")

    def __getattr__(self, name):
        return getattr(self._file, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._file.close()


@pytest.mark.parametrize(
    ("written", "name_part"),
    [("metadata", ".meta.json"), ("offsets", ".passages.idx"), ("side state", ".side.npz")],
)
def test_a_write_cut_short_leaves_the_previous_state(
    tmp_path, embedded, monkeypatch, written, name_part
):
    import builtins

    import leann.index_offsets

    index = tmp_path / "docs.leann"
    old = _corpus(30, seed=23)
    _build(index, old, "pruned", "mips")
    _update(index, "pruned", "mips", add={"a": _text([0.4, 0.1, -0.2, 0.9])}, remove=["p3"])
    old = {k: v for k, v in old.items() if k != "p3"} | {"a": _text([0.4, 0.1, -0.2, 0.9])}
    added, removed = {"b": _text([-0.4, 0.3, 0.2, 0.1])}, ["p8", "a"]
    new = {k: v for k, v in old.items() if k not in removed} | added

    def cut_short_open(file, mode="r", *args, **kwargs):
        opened = builtins.open(file, mode, *args, **kwargs)
        return _CutShort(opened) if "w" in mode and name_part in str(file) else opened

    with monkeypatch.context() as cut:
        for module in (api, leann.index_offsets, hnsw_backend):
            cut.setattr(module, "open", cut_short_open, raising=False)
        with pytest.raises(OSError, match="middle of the write"):
            _update(index, "pruned", "mips", add=added, remove=removed)

    _assert_exact(_search(index), old, "mips")
    _update(index, "pruned", "mips", add=added, remove=removed)
    assert _stored_passages(index) == new
    _assert_exact(_search(index), new, "mips")


@pytest.mark.parametrize("layout", ["leann build", "python"])
def test_an_unfinished_update_names_the_command_that_finishes_it(tmp_path, embedded, layout):
    if layout == "leann build":
        index = tmp_path / ".leann" / "indexes" / "docs" / "documents.leann"
        remedy = "Finish it with `leann rebuild docs --force`"
    else:
        index = tmp_path / "docs.leann"
        remedy = f"Finish it with LeannBuilder.update_index({str(index)!r}) with nothing to add"
    _build(index, _corpus(20, seed=24), "pruned", "mips")
    _marker(index).touch()  # as an update that stopped in the graph swap leaves it
    with pytest.raises(RuntimeError) as error:
        LeannSearcher(str(index), enable_warmup=False, use_daemon=False)
    assert "cannot be opened until that update is finished" in str(error.value)
    assert remedy in str(error.value)


@pytest.mark.parametrize(
    ("refusal", "message"),
    [
        (
            "unfinished update",
            "cannot be opened until that update is finished. Finish it with "
            "`leann rebuild docs --force`",
        ),
        ("unrecorded side state", "Rebuild the index with `leann rebuild docs --force`."),
    ],
)
def test_the_command_a_refusal_names_opens_the_index_again(
    tmp_path, embedded, monkeypatch, refusal, message
):
    import asyncio
    from types import SimpleNamespace

    cli, build, docs = _cli_index(tmp_path, monkeypatch, _corpus(12, seed=26, prefix="f"))
    (docs / "f3.txt").write_text(_text([0.2, -0.5, 0.8, 0.1]), encoding="utf-8")
    asyncio.run(cli.build_index(cli.create_parser().parse_args(build)))
    index = Path(cli.get_index_path("docs"))
    assert _side_counts(index) == (1, 1)
    if refusal == "unfinished update":
        _marker(index).touch()  # as an update that stopped in the graph swap leaves it
    else:
        # As LEANN 0.3.9's LeannBuilder.build_index leaves it: its metadata beside the old side file.
        _edit_meta(index, lambda meta: meta.pop("side_state", None))
    with pytest.raises(RuntimeError) as error:
        LeannSearcher(str(index), enable_warmup=False, use_daemon=False)
    assert message in str(error.value)

    asyncio.run(cli.rebuild_index(SimpleNamespace(index_name="docs", force=True)))
    assert not _marker(index).exists() and not _side_file(index).exists()
    _assert_files_are_searched_exactly(index, docs)


def test_remove_deletes_what_updates_leave_beside_an_app_index(tmp_path, embedded):
    from leann.cli import LeannCLI

    index = tmp_path / "docs.leann"
    _build(index, _corpus(30, seed=25), "pruned", "mips")
    _update(index, "pruned", "mips", add={"a": _text([0.4, 0.1, -0.2, 0.9])}, remove=["p3"])
    # What an update that stopped can leave: the marker, the staged graph, temporary files.
    _marker(index).touch()
    staging = index.with_name("docs.leann.rebuild")
    staging.mkdir()
    (staging / "docs.index").write_bytes(b"staged")
    for name in (
        "docs.leann.side.npz.new",
        "docs.leann.meta.json.tmp",
        "docs.leann.passages.idx.tmp",
    ):
        (tmp_path / name).write_bytes(b"left over")
    (tmp_path / "notes.txt").write_text("the user's own file", encoding="utf-8")
    assert _side_file(index).exists()

    assert LeannCLI()._delete_index_directory(tmp_path, "docs", is_app=True, app_file_base="docs")
    # docs.index and docs.ids.txt are named by the stem; #525 removes them too.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt"]
